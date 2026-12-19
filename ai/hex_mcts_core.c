/*
 * hex_mcts_core.c - Multi-threaded 11x11 Hex MCTS-RAVE-Solver + H-Search (C11)
 *
 * v2 upgrades (exact Hex topology, zero heap churn in hot search loop):
 *  - Win32 / pthread Root Parallelization (up to 16 independent worker arenas,
 *    zero lock contention in hot loops, shared early-stop flag, exact OR/AND
 *    proven-win aggregation across all workers).
 *  - LGRF-2 (2-ply Last-Good-Reply with Forgetting) layered over LGRF-1 and
 *    Save-Bridge (stone + 2-row edge + 3-row wing defense).
 *  - Exact 121-bit H-Search VC/SC engine (hex_vc.h) for proven 0/1-move wins
 *    and sound Mustplay Region root restriction.
 *  - Exact inferior-cell analysis (dead cells + sealed captured pairs) used in
 *    both H-Search and internal-node expansion ordering.
 *  - API version 2 adds thread count, LGR2 controls, H-Search budget, and VC
 *    metadata exports while preserving O(1) cross-move subtree reuse.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define HEX_API __declspec(dllexport)
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#define HEX_API __attribute__((visibility("default")))
#endif

#define HEX_N 11
#define HEX_TOTAL 121
#define HEX_EMPTY 0
#define HEX_RED 1
#define HEX_BLUE 2
#define HEX_API_VERSION 3

#define MAX_STONE_SAVES 12
#define MAX_EDGE_SAVES 4
#define MAX_EDGE3_SAVES 8

#define MAX_WORKERS 16
#define MASTER_NODE_CAP 2500000
#define MASTER_UNTRIED_CAP 50000000
#define WORKER_NODE_CAP 450000
#define WORKER_UNTRIED_CAP 10000000
#define STATS_LOCK_STRIPES 256

/* ------------------------- Lightweight Spinlock -------------------------- */

typedef struct {
    volatile int32_t flag;
} HexSpinLock;

static inline void hex_spin_lock(HexSpinLock *lk) {
    while (__atomic_exchange_n(&lk->flag, 1, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&lk->flag, __ATOMIC_RELAXED)) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
            __asm__ __volatile__("pause" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ __volatile__("pause" ::: "memory");
#endif
        }
    }
}

static inline void hex_spin_unlock(HexSpinLock *lk) {
    __atomic_store_n(&lk->flag, 0, __ATOMIC_RELEASE);
}

/* ----------------------------- Timing & PRNG ----------------------------- */

static double hex_now_sec(void) {
#ifdef _WIN32
    static double inv_freq = 0.0;
    if (inv_freq == 0.0) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        inv_freq = 1.0 / (double)freq.QuadPart;
    }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * inv_freq;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int hex_default_threads(void) {
    int ncpu = 1;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    ncpu = (int)si.dwNumberOfProcessors;
#else
    long v = sysconf(_SC_NPROCESSORS_ONLN);
    if (v > 0) ncpu = (int)v;
#endif
    if (ncpu <= 2) return 1;
    int t = ncpu / 2;
    if (t < 2) t = 2;
    if (t > 12) t = 12;
    return t;
}

typedef struct {
    uint64_t s[4];
} Rng;

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed ? seed : 0x20261219abcdef01ULL;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rng_next(Rng *r) {
    const uint64_t result = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline int rng_randrange(Rng *r, int n) {
    uint32_t x = (uint32_t)rng_next(r);
    return (int)(((uint64_t)x * (uint64_t)(uint32_t)n) >> 32);
}

static inline float rng_unit(Rng *r) {
    return (float)((rng_next(r) >> 40) * (1.0 / 16777216.0));
}

/* -------------------------- Static Read-Only Tables ---------------------- */

typedef struct {
    uint8_t a1;
    uint8_t a2;
    uint8_t partner;
} StoneSave;

typedef struct {
    uint8_t anchor;
    uint8_t partner;
} EdgeSave;

typedef struct {
    uint8_t anchor;
    uint8_t center_edge;
    uint8_t reply_r1;
    uint8_t wing_edge;
} Edge3Save;

static volatile int32_t g_tables_ready = 0;
static uint8_t g_nb[HEX_TOTAL][6];
static uint8_t g_nb_cnt[HEX_TOTAL];
static uint8_t g_ring[HEX_TOTAL][6];     /* 255=OOB_RED, 254=OOB_BLUE */
static uint8_t g_is_corner[HEX_TOTAL];
static float g_static_order[HEX_TOTAL];

static StoneSave g_stone_saves[HEX_TOTAL][MAX_STONE_SAVES];
static uint8_t g_stone_save_cnt[HEX_TOTAL];

static EdgeSave g_edge_saves[3][HEX_TOTAL][MAX_EDGE_SAVES];
static uint8_t g_edge_save_cnt[3][HEX_TOTAL];

static Edge3Save g_edge3_saves[3][HEX_TOTAL][MAX_EDGE3_SAVES];
static uint8_t g_edge3_save_cnt[3][HEX_TOTAL];

static void init_tables(void) {
    if (g_tables_ready) return;
    static const int dq_ring[6] = {0, 1, 1, 0, -1, -1};
    static const int dr_ring[6] = {-1, -1, 0, 1, 1, 0};

    static const int bp_dq[6] = {1, 2, 1, -1, -2, -1};
    static const int bp_dr[6] = {-2, -1, 1, 2, 1, -1};
    static const int bp_c1q[6] = {0, 1, 1, 0, -1, -1};
    static const int bp_c1r[6] = {-1, -1, 0, 1, 1, 0};
    static const int bp_c2q[6] = {1, 1, 0, -1, -1, 0};
    static const int bp_c2r[6] = {-1, 0, 1, 1, 0, -1};

    memset(g_stone_save_cnt, 0, sizeof(g_stone_save_cnt));
    memset(g_edge_save_cnt, 0, sizeof(g_edge_save_cnt));
    memset(g_edge3_save_cnt, 0, sizeof(g_edge3_save_cnt));

    for (int r = 0; r < HEX_N; r++) {
        for (int q = 0; q < HEX_N; q++) {
            int idx = r * HEX_N + q;
            int cnt = 0;
            g_is_corner[idx] = (uint8_t)((q == 0 || q == HEX_N - 1) && (r == 0 || r == HEX_N - 1));
            g_static_order[idx] = -(float)(abs(q - 5) + abs(r - 5)) - 0.65f * (float)abs((q + r) - 10);
            for (int d = 0; d < 6; d++) {
                int nq = q + dq_ring[d];
                int nr = r + dr_ring[d];
                if (nq >= 0 && nq < HEX_N && nr >= 0 && nr < HEX_N) {
                    uint8_t nidx = (uint8_t)(nr * HEX_N + nq);
                    g_nb[idx][cnt++] = nidx;
                    g_ring[idx][d] = nidx;
                } else if (nr < 0 || nr >= HEX_N) {
                    g_ring[idx][d] = 255; /* RED edge */
                } else {
                    g_ring[idx][d] = 254; /* BLUE edge */
                }
            }
            g_nb_cnt[idx] = (uint8_t)cnt;
        }
    }

    /* Standard 2-empty stone bridges (deduplicated by anchor pair) */
    uint8_t seen_pair[HEX_TOTAL][HEX_TOTAL];
    memset(seen_pair, 0, sizeof(seen_pair));
    for (int r = 0; r < HEX_N; r++) {
        for (int q = 0; q < HEX_N; q++) {
            int a1 = r * HEX_N + q;
            for (int p = 0; p < 6; p++) {
                int tq = q + bp_dq[p];
                int tr = r + bp_dr[p];
                if (tq < 0 || tq >= HEX_N || tr < 0 || tr >= HEX_N) continue;
                int a2 = tr * HEX_N + tq;
                int lo = a1 < a2 ? a1 : a2;
                int hi = a1 < a2 ? a2 : a1;
                if (seen_pair[lo][hi]) continue;
                seen_pair[lo][hi] = 1;
                int p1 = (r + bp_c1r[p]) * HEX_N + (q + bp_c1q[p]);
                int p2 = (r + bp_c2r[p]) * HEX_N + (q + bp_c2q[p]);
                if (g_stone_save_cnt[p1] < MAX_STONE_SAVES) {
                    g_stone_saves[p1][g_stone_save_cnt[p1]++] = (StoneSave){(uint8_t)a1, (uint8_t)a2, (uint8_t)p2};
                }
                if (g_stone_save_cnt[p2] < MAX_STONE_SAVES) {
                    g_stone_saves[p2][g_stone_save_cnt[p2]++] = (StoneSave){(uint8_t)a1, (uint8_t)a2, (uint8_t)p1};
                }
            }
        }
    }

    /* 2nd-row edge bridges */
    for (int q = 0; q < HEX_N - 1; q++) {
        uint8_t anc = (uint8_t)(HEX_N + q), p1 = (uint8_t)q, p2 = (uint8_t)(q + 1);
        g_edge_saves[HEX_RED][p1][g_edge_save_cnt[HEX_RED][p1]++] = (EdgeSave){anc, p2};
        g_edge_saves[HEX_RED][p2][g_edge_save_cnt[HEX_RED][p2]++] = (EdgeSave){anc, p1};
    }
    for (int q = 1; q < HEX_N; q++) {
        uint8_t anc = (uint8_t)((HEX_N - 2) * HEX_N + q);
        uint8_t p1 = (uint8_t)((HEX_N - 1) * HEX_N + q);
        uint8_t p2 = (uint8_t)((HEX_N - 1) * HEX_N + q - 1);
        g_edge_saves[HEX_RED][p1][g_edge_save_cnt[HEX_RED][p1]++] = (EdgeSave){anc, p2};
        g_edge_saves[HEX_RED][p2][g_edge_save_cnt[HEX_RED][p2]++] = (EdgeSave){anc, p1};
    }
    for (int r = 0; r < HEX_N - 1; r++) {
        uint8_t anc = (uint8_t)(r * HEX_N + 1);
        uint8_t p1 = (uint8_t)(r * HEX_N);
        uint8_t p2 = (uint8_t)((r + 1) * HEX_N);
        g_edge_saves[HEX_BLUE][p1][g_edge_save_cnt[HEX_BLUE][p1]++] = (EdgeSave){anc, p2};
        g_edge_saves[HEX_BLUE][p2][g_edge_save_cnt[HEX_BLUE][p2]++] = (EdgeSave){anc, p1};
    }
    for (int r = 1; r < HEX_N; r++) {
        uint8_t anc = (uint8_t)(r * HEX_N + HEX_N - 2);
        uint8_t p1 = (uint8_t)(r * HEX_N + HEX_N - 1);
        uint8_t p2 = (uint8_t)((r - 1) * HEX_N + HEX_N - 1);
        g_edge_saves[HEX_BLUE][p1][g_edge_save_cnt[HEX_BLUE][p1]++] = (EdgeSave){anc, p2};
        g_edge_saves[HEX_BLUE][p2][g_edge_save_cnt[HEX_BLUE][p2]++] = (EdgeSave){anc, p1};
    }

    /* 3rd-row edge wing defense (verified safe: creates exact 2-row bridge) */
    for (int q = 0; q < HEX_N - 2; q++) {
        uint8_t anc = (uint8_t)(2 * HEX_N + q);
        uint8_t a = (uint8_t)(HEX_N + q), c0 = (uint8_t)q;
        uint8_t c1 = (uint8_t)(q + 1);
        uint8_t b = (uint8_t)(HEX_N + q + 1), c2 = (uint8_t)(q + 2);
        g_edge3_saves[HEX_RED][a][g_edge3_save_cnt[HEX_RED][a]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_RED][c0][g_edge3_save_cnt[HEX_RED][c0]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_RED][b][g_edge3_save_cnt[HEX_RED][b]++] = (Edge3Save){anc, c1, a, c0};
        g_edge3_saves[HEX_RED][c2][g_edge3_save_cnt[HEX_RED][c2]++] = (Edge3Save){anc, c1, a, c0};
    }
    for (int q = 2; q < HEX_N; q++) {
        uint8_t anc = (uint8_t)((HEX_N - 3) * HEX_N + q);
        uint8_t a = (uint8_t)((HEX_N - 2) * HEX_N + q), c0 = (uint8_t)((HEX_N - 1) * HEX_N + q);
        uint8_t c1 = (uint8_t)((HEX_N - 1) * HEX_N + q - 1);
        uint8_t b = (uint8_t)((HEX_N - 2) * HEX_N + q - 1), c2 = (uint8_t)((HEX_N - 1) * HEX_N + q - 2);
        g_edge3_saves[HEX_RED][a][g_edge3_save_cnt[HEX_RED][a]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_RED][c0][g_edge3_save_cnt[HEX_RED][c0]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_RED][b][g_edge3_save_cnt[HEX_RED][b]++] = (Edge3Save){anc, c1, a, c0};
        g_edge3_saves[HEX_RED][c2][g_edge3_save_cnt[HEX_RED][c2]++] = (Edge3Save){anc, c1, a, c0};
    }
    for (int r = 0; r < HEX_N - 2; r++) {
        uint8_t anc = (uint8_t)(r * HEX_N + 2);
        uint8_t a = (uint8_t)(r * HEX_N + 1), c0 = (uint8_t)(r * HEX_N);
        uint8_t c1 = (uint8_t)((r + 1) * HEX_N);
        uint8_t b = (uint8_t)((r + 1) * HEX_N + 1), c2 = (uint8_t)((r + 2) * HEX_N);
        g_edge3_saves[HEX_BLUE][a][g_edge3_save_cnt[HEX_BLUE][a]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_BLUE][c0][g_edge3_save_cnt[HEX_BLUE][c0]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_BLUE][b][g_edge3_save_cnt[HEX_BLUE][b]++] = (Edge3Save){anc, c1, a, c0};
        g_edge3_saves[HEX_BLUE][c2][g_edge3_save_cnt[HEX_BLUE][c2]++] = (Edge3Save){anc, c1, a, c0};
    }
    for (int r = 2; r < HEX_N; r++) {
        uint8_t anc = (uint8_t)(r * HEX_N + HEX_N - 3);
        uint8_t a = (uint8_t)(r * HEX_N + HEX_N - 2), c0 = (uint8_t)(r * HEX_N + HEX_N - 1);
        uint8_t c1 = (uint8_t)((r - 1) * HEX_N + HEX_N - 1);
        uint8_t b = (uint8_t)((r - 1) * HEX_N + HEX_N - 2), c2 = (uint8_t)((r - 2) * HEX_N + HEX_N - 1);
        g_edge3_saves[HEX_BLUE][a][g_edge3_save_cnt[HEX_BLUE][a]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_BLUE][c0][g_edge3_save_cnt[HEX_BLUE][c0]++] = (Edge3Save){anc, c1, b, c2};
        g_edge3_saves[HEX_BLUE][b][g_edge3_save_cnt[HEX_BLUE][b]++] = (Edge3Save){anc, c1, a, c0};
        g_edge3_saves[HEX_BLUE][c2][g_edge3_save_cnt[HEX_BLUE][c2]++] = (Edge3Save){anc, c1, a, c0};
    }

    g_tables_ready = 1;
}

/* ------------------------ Fast Bitboard Win & Dead Checks ---------------- */

static inline int red_won_bitboard(const uint16_t r_mask[HEX_N]) {
    if (!r_mask[0] || !r_mask[HEX_N - 1]) return 0;
    uint16_t reach[HEX_N];
    memset(reach, 0, sizeof(reach));
    reach[0] = r_mask[0];
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int r = 0; r < HEX_N; r++) {
            uint16_t w = reach[r];
            if (!w) continue;
            uint16_t s = r_mask[r];
            uint16_t prev;
            do {
                prev = w;
                w |= (uint16_t)(((w << 1) | (w >> 1)) & s);
            } while (w != prev);
            reach[r] = w;
            if (r < HEX_N - 1) {
                uint16_t dn = (uint16_t)((w | (w >> 1)) & r_mask[r + 1]);
                if (dn & (uint16_t)~reach[r + 1]) {
                    reach[r + 1] |= dn;
                    if (r + 1 == HEX_N - 1) return 1;
                    changed = 1;
                }
            }
            if (r > 0) {
                uint16_t up = (uint16_t)((w | (w << 1)) & r_mask[r - 1]);
                if (up & (uint16_t)~reach[r - 1]) {
                    reach[r - 1] |= up;
                    changed = 1;
                }
            }
        }
    }
    return reach[HEX_N - 1] != 0;
}

static inline int blue_won_bitboard(const uint16_t b_col_mask[HEX_N]) {
    if (!b_col_mask[0] || !b_col_mask[HEX_N - 1]) return 0;
    uint16_t reach[HEX_N];
    memset(reach, 0, sizeof(reach));
    reach[0] = b_col_mask[0];
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int q = 0; q < HEX_N; q++) {
            uint16_t w = reach[q];
            if (!w) continue;
            uint16_t s = b_col_mask[q];
            uint16_t prev;
            do {
                prev = w;
                w |= (uint16_t)(((w << 1) | (w >> 1)) & s);
            } while (w != prev);
            reach[q] = w;
            if (q < HEX_N - 1) {
                uint16_t rt = (uint16_t)((w | (w >> 1)) & b_col_mask[q + 1]);
                if (rt & (uint16_t)~reach[q + 1]) {
                    reach[q + 1] |= rt;
                    if (q + 1 == HEX_N - 1) return 1;
                    changed = 1;
                }
            }
            if (q > 0) {
                uint16_t lf = (uint16_t)((w | (w << 1)) & b_col_mask[q - 1]);
                if (lf & (uint16_t)~reach[q - 1]) {
                    reach[q - 1] |= lf;
                    changed = 1;
                }
            }
        }
    }
    return reach[HEX_N - 1] != 0;
}

static inline int is_dead_cell_c(const uint8_t board[HEX_TOTAL], int idx) {
    if (board[idx] != HEX_EMPTY || g_is_corner[idx]) return 0;
    uint8_t ring[6];
    for (int i = 0; i < 6; i++) {
        uint8_t ref = g_ring[idx][i];
        ring[i] = (ref == 255) ? HEX_RED : ((ref == 254) ? HEX_BLUE : board[ref]);
    }
    for (int i = 0; i < 6; i++) {
        uint8_t a = ring[i];
        if (!a) continue;
        uint8_t b = ring[(i + 1) % 6];
        if (a != b) continue;
        uint8_t c = ring[(i + 2) % 6];
        uint8_t d = ring[(i + 3) % 6];
        uint8_t e = ring[(i + 4) % 6];
        /* Pattern 1: 4 contiguous same color */
        if (a == c && a == d) return 1;
        /* Pattern 2: 3 contiguous same color + opposite enemy */
        if (a == c && e != HEX_EMPTY && e != a) return 1;
        /* Pattern 3: 2 contiguous same color + 2 contiguous opposite enemy */
        if (d != HEX_EMPTY && d == e && d != a) return 1;
    }
    return 0;
}

/* Include exact H-Search VC/SC & Inferior Cell engine */
#include "hex_vc.h"

/* --------------------- Save-Bridge & Rollout Policy ---------------------- */

static inline int save_bridge_reply(const uint8_t board[HEX_TOTAL], int last_idx,
                                    uint8_t current, int use_edge3) {
    int cnt = g_stone_save_cnt[last_idx];
    for (int i = 0; i < cnt; i++) {
        StoneSave sv = g_stone_saves[last_idx][i];
        if (board[sv.partner] == HEX_EMPTY && board[sv.a1] == current && board[sv.a2] == current) {
            return (int)sv.partner;
        }
    }
    cnt = g_edge_save_cnt[current][last_idx];
    for (int i = 0; i < cnt; i++) {
        EdgeSave sv = g_edge_saves[current][last_idx][i];
        if (board[sv.partner] == HEX_EMPTY && board[sv.anchor] == current) {
            return (int)sv.partner;
        }
    }
    if (use_edge3) {
        cnt = g_edge3_save_cnt[current][last_idx];
        for (int i = 0; i < cnt; i++) {
            Edge3Save sv = g_edge3_saves[current][last_idx][i];
            if (board[sv.anchor] == current &&
                board[sv.center_edge] == HEX_EMPTY &&
                board[sv.reply_r1] == HEX_EMPTY &&
                board[sv.wing_edge] == HEX_EMPTY) {
                return (int)sv.reply_r1;
            }
        }
    }
    return -1;
}

/* ------------------------ Arena Node & Config Structs -------------------- */

typedef struct {
    uint32_t visits;
    uint32_t wins;
    uint64_t amaf_packed; /* low 32 = amaf_visits, high 32 = amaf_wins */
    float prior_visits;
    float prior_wins;
    float prior_prob;
    int32_t parent;
    int32_t first_child;
    int32_t next_sibling;
    int32_t untried_off;
    uint8_t untried_len;
    uint8_t untried_pos;
    int16_t move_idx;
    uint8_t to_move;
    uint8_t expanded;
    uint8_t proven_winner;
    uint8_t n_children;
} Node;

typedef struct {
    float explore_c;
    float rave_equiv_bias;
    float rave_k;
    float prog_bias;
    float prior_visits;
    int32_t expand_threshold;
    int32_t pw_base;
    float pw_coeff;
    int32_t use_edge3_rollout;
    int32_t use_lgr;
    float lgr_prob;
    int32_t use_dead_prune_tree;
    int32_t use_amaf_only_random;
    int32_t min_iterations;
    int32_t stop_on_root_proven;
    /* v2 fields */
    int32_t num_threads;      /* 0 = auto, 1..MAX_WORKERS */
    int32_t use_lgr2;
    float lgr2_prob;
    int32_t use_hsearch_vc;
    int32_t use_inferior_fill;
    float vc_time_ms;
    int32_t use_shared_tree;  /* 1 = MoHex-style shared tree + virtual loss */
} SearchParams;

typedef struct {
    Node *pool;
    int32_t pool_cap;
    int32_t pool_used;

    uint8_t *untried_pool;
    int32_t untried_cap;
    int32_t untried_used;

    int32_t root_idx;
    uint8_t cached_hist_moves[HEX_TOTAL];
    uint8_t cached_hist_colors[HEX_TOTAL];
    int32_t cached_hist_len;
    uint8_t cached_player;

    int16_t lgr1[3][HEX_TOTAL];
    int16_t lgr2[3][HEX_TOTAL][HEX_TOTAL];

    Rng rng;
} WorkerArena;

typedef struct {
    WorkerArena workers[MAX_WORKERS];
    int32_t workers_allocated;
    uint64_t base_seed;
    uint64_t search_seq;
    VCWorkspace *vc_ws;
    HexSpinLock alloc_lock;
    HexSpinLock stats_locks[STATS_LOCK_STRIPES];
    Rng shared_rng[MAX_WORKERS];
    int16_t shared_lgr1[MAX_WORKERS][3][HEX_TOTAL];
} HexMCTSEngine;

static void reset_lgr(WorkerArena *w) {
    memset(w->lgr1, -1, sizeof(w->lgr1));
    memset(w->lgr2, -1, sizeof(w->lgr2));
}

static int init_worker(WorkerArena *w, int32_t node_cap, int32_t untried_cap, uint64_t seed) {
    w->pool_cap = node_cap;
    w->pool = (Node *)malloc((size_t)node_cap * sizeof(Node));
    w->untried_cap = untried_cap;
    w->untried_pool = (uint8_t *)malloc((size_t)untried_cap);
    if (!w->pool || !w->untried_pool) {
        free(w->pool);
        free(w->untried_pool);
        w->pool = NULL;
        w->untried_pool = NULL;
        return 0;
    }
    w->pool_used = 0;
    w->untried_used = 0;
    w->root_idx = -1;
    w->cached_hist_len = -1;
    w->cached_player = 0;
    reset_lgr(w);
    rng_seed(&w->rng, seed);
    return 1;
}

static void free_worker(WorkerArena *w) {
    free(w->pool);
    free(w->untried_pool);
    w->pool = NULL;
    w->untried_pool = NULL;
    w->pool_cap = 0;
    w->untried_cap = 0;
}

static int ensure_workers(HexMCTSEngine *e, int count) {
    if (count < 1) count = 1;
    if (count > MAX_WORKERS) count = MAX_WORKERS;
    while (e->workers_allocated < count) {
        int idx = e->workers_allocated;
        uint64_t seed = e->base_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(idx + 1));
        if (!init_worker(&e->workers[idx], WORKER_NODE_CAP, WORKER_UNTRIED_CAP, seed)) {
            break;
        }
        e->workers_allocated++;
    }
    return e->workers_allocated;
}

static inline int32_t alloc_node(WorkerArena *w, uint8_t to_move, int16_t move_idx,
                                 int32_t parent, float prior_visits, float prior_wins,
                                 float prior_prob) {
    if (w->pool_used >= w->pool_cap) return -1;
    int32_t id = w->pool_used++;
    Node *n = &w->pool[id];
    n->visits = 0;
    n->wins = 0u;
    n->amaf_packed = 0ULL;
    n->prior_visits = prior_visits;
    n->prior_wins = prior_wins;
    n->prior_prob = prior_prob;
    n->parent = parent;
    n->first_child = -1;
    n->next_sibling = -1;
    n->untried_off = -1;
    n->untried_len = 0;
    n->untried_pos = 0;
    n->move_idx = move_idx;
    n->to_move = to_move;
    n->expanded = 0;
    n->proven_winner = 0;
    n->n_children = 0;
    return id;
}

static inline int32_t find_child(const WorkerArena *w, int32_t parent_id, int move_idx) {
    int32_t cid = w->pool[parent_id].first_child;
    while (cid >= 0) {
        if (w->pool[cid].move_idx == move_idx) return cid;
        cid = w->pool[cid].next_sibling;
    }
    return -1;
}

HEX_API int hex_mcts_api_version(void) {
    return HEX_API_VERSION;
}

HEX_API HexMCTSEngine *hex_mcts_create(uint64_t seed) {
    init_tables();
    HexMCTSEngine *e = (HexMCTSEngine *)calloc(1, sizeof(HexMCTSEngine));
    if (!e) return NULL;
    e->base_seed = seed ? seed : 0x20261219abcdef01ULL;
    e->search_seq = 0;
    e->vc_ws = (VCWorkspace *)calloc(1, sizeof(VCWorkspace));
    if (!e->vc_ws) {
        free(e);
        return NULL;
    }
    if (!init_worker(&e->workers[0], MASTER_NODE_CAP, MASTER_UNTRIED_CAP, e->base_seed)) {
        free(e->vc_ws);
        free(e);
        return NULL;
    }
    e->workers_allocated = 1;
    e->alloc_lock.flag = 0;
    for (int i = 0; i < STATS_LOCK_STRIPES; i++) e->stats_locks[i].flag = 0;
    memset(e->shared_lgr1, -1, sizeof(e->shared_lgr1));
    return e;
}

HEX_API void hex_mcts_destroy(HexMCTSEngine *e) {
    if (!e) return;
    for (int i = 0; i < e->workers_allocated; i++) {
        free_worker(&e->workers[i]);
    }
    free(e->vc_ws);
    free(e);
}

HEX_API void hex_mcts_seed(HexMCTSEngine *e, uint64_t seed) {
    if (!e) return;
    e->base_seed = seed ? seed : 0x20261219abcdef01ULL;
    for (int i = 0; i < e->workers_allocated; i++) {
        uint64_t ws = e->base_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1));
        rng_seed(&e->workers[i].rng, ws);
    }
}

HEX_API void hex_mcts_reset(HexMCTSEngine *e) {
    if (!e) return;
    for (int i = 0; i < e->workers_allocated; i++) {
        WorkerArena *w = &e->workers[i];
        w->pool_used = 0;
        w->untried_used = 0;
        w->root_idx = -1;
        w->cached_hist_len = -1;
        w->cached_player = 0;
        reset_lgr(w);
    }
    memset(e->shared_lgr1, -1, sizeof(e->shared_lgr1));
}

/* --------------------- Child Selection & Node Expansion ------------------ */

static int32_t select_rave_child(const WorkerArena *w, int32_t node_id,
                                 const SearchParams *sp, int is_root) {
    const Node *node = &w->pool[node_id];
    uint8_t to_move = node->to_move;
    uint8_t opp = (uint8_t)(to_move == HEX_RED ? HEX_BLUE : HEX_RED);

    int32_t cid = node->first_child;
    int32_t fallback = -1;
    uint32_t fallback_visits = 0;
    int32_t best = -1;
    float best_score = -1e9f;

    float log_parent = logf((float)(node->visits + 1u));
    float explore_c = sp->explore_c;
    float rave_b = sp->rave_equiv_bias;
    float rave_k = sp->rave_k;
    float pbias = is_root ? sp->prog_bias : 0.0f;

    while (cid >= 0) {
        const Node *ch = &w->pool[cid];
        if (ch->proven_winner == to_move) return cid;
        if (ch->proven_winner == opp) {
            if (fallback < 0 || ch->visits > fallback_visits) {
                fallback = cid;
                fallback_visits = ch->visits;
            }
            cid = ch->next_sibling;
            continue;
        }
        float v = (float)ch->visits + ch->prior_visits;
        float q_mc = (v > 0.0f) ? (((float)ch->wins + ch->prior_wins) / v) : 0.5f;
        float q = q_mc;
        uint32_t av_u = (uint32_t)(ch->amaf_packed & 0xFFFFFFFFULL);
        if (av_u > 0u) {
            float av = (float)av_u;
            float q_rave = (float)(ch->amaf_packed >> 32) / av;
            float beta;
            if (rave_k > 0.0f) {
                beta = sqrtf(rave_k / (3.0f * v + rave_k));
            } else {
                beta = av / (v + av + rave_b * v * av);
            }
            q = (1.0f - beta) * q_mc + beta * q_rave;
        }
        float explore = (explore_c > 0.0f)
            ? (explore_c * sqrtf(log_parent / ((float)ch->visits + 1.0f)))
            : 0.0f;
        float bias = (pbias > 0.0f) ? (pbias * ch->prior_prob / ((float)ch->visits + 1.0f)) : 0.0f;
        float score = q + explore + bias;
        if (score > best_score) {
            best_score = score;
            best = cid;
        }
        cid = ch->next_sibling;
    }
    return (best >= 0) ? best : fallback;
}

static void expand_internal_node(WorkerArena *w, int32_t node_id,
                                 const uint8_t board[HEX_TOTAL],
                                 const uint8_t empties[HEX_TOTAL], int n_empty,
                                 int last_idx, const SearchParams *sp) {
    Node *node = &w->pool[node_id];
    if (w->untried_used + n_empty > w->untried_cap) {
        node->expanded = 1;
        node->untried_len = 0;
        node->untried_pos = 0;
        return;
    }

    uint8_t to_m = node->to_move;
    uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);
    int reply = (last_idx >= 0)
        ? save_bridge_reply(board, last_idx, to_m, sp->use_edge3_rollout)
        : -1;

    uint8_t is_hot[HEX_TOTAL];
    memset(is_hot, 0, sizeof(is_hot));
    if (last_idx >= 0) {
        int ncnt = g_nb_cnt[last_idx];
        for (int i = 0; i < ncnt; i++) is_hot[g_nb[last_idx][i]] = 1;
    }

    float scores[HEX_TOTAL];
    uint8_t moves[HEX_TOTAL];
    int mcnt = 0;

    for (int i = 0; i < n_empty; i++) {
        uint8_t idx = empties[i];
        if (sp->use_dead_prune_tree && (int)idx != reply && is_dead_cell_c(board, idx)) {
            continue;
        }
        float s = g_static_order[idx];
        if ((int)idx == reply) {
            s += 100.0f;
        } else {
            if (is_hot[idx]) s += 10.0f;
            /* Lightly demote opponent-sealed edge/pair captured cells in internal ordering */
            if (sp->use_inferior_fill && !g_is_corner[idx]) {
                int cnt = g_nb_cnt[idx];
                for (int k = 0; k < cnt; k++) {
                    int nb = (int)g_nb[idx][k];
                    if (board[nb] == HEX_EMPTY && !g_is_corner[nb]) {
                        if (cell_sealed_except(board, idx, nb, opp) &&
                            cell_sealed_except(board, nb, idx, opp)) {
                            s -= 40.0f;
                            break;
                        }
                    }
                }
            }
        }
        moves[mcnt] = idx;
        scores[mcnt] = s;
        mcnt++;
    }

    if (mcnt == 0) {
        for (int i = 0; i < n_empty; i++) {
            uint8_t idx = empties[i];
            moves[mcnt] = idx;
            scores[mcnt] = g_static_order[idx];
            mcnt++;
        }
    }

    for (int i = 1; i < mcnt; i++) {
        uint8_t mv = moves[i];
        float sc = scores[i];
        int j = i - 1;
        while (j >= 0 && scores[j] < sc) {
            moves[j + 1] = moves[j];
            scores[j + 1] = scores[j];
            j--;
        }
        moves[j + 1] = mv;
        scores[j + 1] = sc;
    }

    node->untried_off = w->untried_used;
    node->untried_len = (uint8_t)mcnt;
    node->untried_pos = 0;
    memcpy(w->untried_pool + w->untried_used, moves, (size_t)mcnt);
    w->untried_used += mcnt;
    node->expanded = 1;
}

static int32_t widen_node(WorkerArena *w, int32_t node_id) {
    Node *node = &w->pool[node_id];
    if (node->untried_pos >= node->untried_len) return -1;
    uint8_t next_idx = w->untried_pool[node->untried_off + node->untried_pos++];
    uint8_t next_player = (uint8_t)(node->to_move == HEX_RED ? HEX_BLUE : HEX_RED);
    int32_t cid = alloc_node(w, next_player, (int16_t)next_idx, node_id, 0.0f, 0.0f, 0.0f);
    if (cid < 0) return -1;
    node = &w->pool[node_id];
    w->pool[cid].next_sibling = node->first_child;
    __atomic_store_n(&node->first_child, cid, __ATOMIC_RELEASE);
    __atomic_store_n(&node->n_children, (uint8_t)(node->n_children + 1u), __ATOMIC_RELEASE);
    return cid;
}

/* ------------------ Shared-Tree + Virtual Loss Worker -------------------- */

typedef struct {
    HexMCTSEngine *engine;
    int worker_id;
    const uint8_t *base_board;
    const uint8_t *base_empties;
    const int8_t *base_pos;
    const uint16_t *base_red_row;
    const uint16_t *base_blue_col;
    int base_n_empty;
    int base_red_cnt;
    int base_blue_cnt;
    int base_last_idx;
    uint8_t player_to_move;
    const SearchParams *sp;
    double deadline;
    volatile int32_t *cancel_flag;
    volatile int32_t *shared_stop;
    int32_t root_id;
    int32_t iterations;
} SharedTask;

static int32_t select_rave_child_shared(const WorkerArena *w, int32_t node_id,
                                        const SearchParams *sp, int is_root) {
    const Node *node = &w->pool[node_id];
    uint8_t to_move = node->to_move;
    uint8_t opp = (uint8_t)(to_move == HEX_RED ? HEX_BLUE : HEX_RED);

    uint32_t p_visits = __atomic_load_n(&node->visits, __ATOMIC_RELAXED);
    float log_parent = logf((float)(p_visits + 1u));
    float explore_c = sp->explore_c;
    float rave_b = sp->rave_equiv_bias;
    float rave_k = sp->rave_k;
    float pbias = is_root ? sp->prog_bias : 0.0f;

    int32_t cid = __atomic_load_n(&node->first_child, __ATOMIC_ACQUIRE);
    int32_t fallback = -1;
    uint32_t fallback_visits = 0;
    int32_t best = -1;
    float best_score = -1e9f;

    while (cid >= 0) {
        const Node *ch = &w->pool[cid];
        uint8_t pw = __atomic_load_n(&ch->proven_winner, __ATOMIC_RELAXED);
        uint32_t cv = __atomic_load_n(&ch->visits, __ATOMIC_RELAXED);
        if (pw == to_move) return cid;
        if (pw == opp) {
            if (fallback < 0 || cv > fallback_visits) {
                fallback = cid;
                fallback_visits = cv;
            }
            cid = __atomic_load_n(&ch->next_sibling, __ATOMIC_ACQUIRE);
            continue;
        }
        float v = (float)cv + ch->prior_visits;
        float cw = (float)__atomic_load_n(&ch->wins, __ATOMIC_RELAXED);
        float q_mc = (v > 0.0f) ? ((cw + ch->prior_wins) / v) : 0.5f;
        float q = q_mc;
        uint64_t ap = __atomic_load_n(&ch->amaf_packed, __ATOMIC_RELAXED);
        uint32_t av_u = (uint32_t)(ap & 0xFFFFFFFFULL);
        if (av_u > 0u) {
            float av = (float)av_u;
            float q_rave = (float)(ap >> 32) / av;
            float beta = (rave_k > 0.0f)
                ? sqrtf(rave_k / (3.0f * v + rave_k))
                : (av / (v + av + rave_b * v * av));
            q = (1.0f - beta) * q_mc + beta * q_rave;
        }
        float explore = (explore_c > 0.0f)
            ? (explore_c * sqrtf(log_parent / ((float)cv + 1.0f)))
            : 0.0f;
        float bias = (pbias > 0.0f) ? (pbias * ch->prior_prob / ((float)cv + 1.0f)) : 0.0f;
        float score = q + explore + bias;
        if (score > best_score) {
            best_score = score;
            best = cid;
        }
        cid = __atomic_load_n(&ch->next_sibling, __ATOMIC_ACQUIRE);
    }
    return (best >= 0) ? best : fallback;
}

static void run_shared_task(SharedTask *t) {
    HexMCTSEngine *e = t->engine;
    WorkerArena *w = &e->workers[0];
    const SearchParams *sp = t->sp;
    int32_t root_id = t->root_id;
    uint8_t player_to_move = t->player_to_move;
    Rng *rng = &e->shared_rng[t->worker_id];
    int16_t (*lgr1)[HEX_TOTAL] = e->shared_lgr1[t->worker_id];

    int32_t iterations = 0;
    int32_t min_iters = sp->min_iterations > 0 ? sp->min_iterations : 1;
    int use_edge3 = sp->use_edge3_rollout;
    int use_lgr = sp->use_lgr;
    float lgr_prob = sp->lgr_prob;
    int pw_base = sp->pw_base;
    float pw_coeff = sp->pw_coeff;
    int expand_thr = sp->expand_threshold;
    int only_rand_amaf = sp->use_amaf_only_random;
    int stop_proven = sp->stop_on_root_proven;
    double deadline = t->deadline;

    uint8_t board[HEX_TOTAL];
    uint8_t empties[HEX_TOTAL];
    int8_t pos[HEX_TOTAL];
    uint16_t red_row[HEX_N];
    uint16_t blue_col[HEX_N];
    int16_t rollout_opp[HEX_TOTAL];
    int16_t rollout_rep[HEX_TOTAL];
    uint8_t rollout_clr[HEX_TOTAL];
    int32_t path[HEX_TOTAL + 2];
    /* Thread-local root AMAF accumulator flushed every 32 rollouts to eliminate
       root cache-line bouncing across 8-16 cores! */
    uint32_t local_ramaf_v[HEX_TOTAL];
    uint32_t local_ramaf_w[HEX_TOTAL];
    memset(local_ramaf_v, 0, sizeof(local_ramaf_v));
    memset(local_ramaf_w, 0, sizeof(local_ramaf_w));
    int flush_cnt = 0;

    while (1) {
        if (iterations >= min_iters) {
            if ((iterations & 63) == 0) {
                if (hex_now_sec() >= deadline) break;
                if (t->cancel_flag && *t->cancel_flag) break;
                if (t->shared_stop && __atomic_load_n(t->shared_stop, __ATOMIC_RELAXED)) break;
            }
        }
        if (stop_proven && __atomic_load_n(&w->pool[root_id].proven_winner, __ATOMIC_RELAXED) == player_to_move) {
            if (t->shared_stop) __atomic_store_n(t->shared_stop, 1, __ATOMIC_RELEASE);
            break;
        }
        if (__atomic_load_n(&w->pool_used, __ATOMIC_RELAXED) >= w->pool_cap - 64) break;

        memcpy(board, t->base_board, HEX_TOTAL);
        memcpy(empties, t->base_empties, HEX_TOTAL);
        memcpy(pos, t->base_pos, HEX_TOTAL);
        memcpy(red_row, t->base_red_row, sizeof(red_row));
        memcpy(blue_col, t->base_blue_col, sizeof(blue_col));

        int n_empty = t->base_n_empty;
        int red_cnt = t->base_red_cnt;
        int blue_cnt = t->base_blue_cnt;
        int last_idx = t->base_last_idx;
        uint64_t red_lo = 0, red_hi = 0;
        uint64_t blue_lo = 0, blue_hi = 0;

        /* 1. Selection with 1-visit Virtual Loss (skip atomic on root_id itself
              since explore_c==0 never reads parent visits; merged once at search end!) */
        int32_t node_id = root_id;
        int depth = 0;
        path[depth++] = root_id;

        while (__atomic_load_n(&w->pool[node_id].proven_winner, __ATOMIC_RELAXED) == 0 && n_empty > 0) {
            Node *cur = &w->pool[node_id];
            uint32_t cv = __atomic_load_n(&cur->visits, __ATOMIC_RELAXED);
            if (!__atomic_load_n(&cur->expanded, __ATOMIC_ACQUIRE)) {
                if ((int)cv >= expand_thr) {
                    hex_spin_lock(&e->alloc_lock);
                    if (!cur->expanded) {
                        expand_internal_node(w, node_id, board, empties, n_empty, last_idx, sp);
                        __atomic_store_n(&cur->expanded, 1, __ATOMIC_RELEASE);
                    }
                    hex_spin_unlock(&e->alloc_lock);
                } else {
                    break;
                }
            }

            int32_t cid = -1;
            if (__atomic_load_n(&cur->untried_pos, __ATOMIC_RELAXED) < cur->untried_len) {
                int max_ch = pw_base + (int)(pw_coeff * sqrtf((float)(cv + 1u)));
                if ((int)__atomic_load_n(&cur->n_children, __ATOMIC_RELAXED) < max_ch) {
                    hex_spin_lock(&e->alloc_lock);
                    if (cur->untried_pos < cur->untried_len &&
                        (int)cur->n_children < max_ch) {
                        cid = widen_node(w, node_id);
                    }
                    hex_spin_unlock(&e->alloc_lock);
                }
                if (cid < 0 && __atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE) >= 0) {
                    cid = select_rave_child_shared(w, node_id, sp, node_id == root_id);
                }
            } else if (__atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE) >= 0) {
                cid = select_rave_child_shared(w, node_id, sp, node_id == root_id);
            } else {
                break;
            }
            if (cid < 0) break;

            uint8_t mover = cur->to_move;
            int idx = (int)w->pool[cid].move_idx;
            int r = idx / HEX_N, q = idx % HEX_N;

            n_empty--;
            int p = pos[idx];
            uint8_t tail = empties[n_empty];
            empties[p] = tail;
            pos[tail] = (int8_t)p;
            pos[idx] = -1;

            board[idx] = mover;
            if (mover == HEX_RED) {
                red_cnt++;
                red_row[r] |= (uint16_t)(1u << q);
                if (idx < 64) red_lo |= (1ULL << idx);
                else red_hi |= (1ULL << (idx - 64));
            } else {
                blue_cnt++;
                blue_col[q] |= (uint16_t)(1u << r);
                if (idx < 64) blue_lo |= (1ULL << idx);
                else blue_hi |= (1ULL << (idx - 64));
            }

            last_idx = idx;
            node_id = cid;
            if (depth < HEX_TOTAL + 1) path[depth++] = node_id;
            uint32_t prev_v = __atomic_fetch_add(&w->pool[node_id].visits, 1u, __ATOMIC_RELAXED);

            if (__atomic_load_n(&w->pool[node_id].proven_winner, __ATOMIC_RELAXED) == 0) {
                if (mover == HEX_RED && red_cnt >= HEX_N && red_won_bitboard(red_row)) {
                    __atomic_store_n(&w->pool[node_id].proven_winner, HEX_RED, __ATOMIC_RELEASE);
                    break;
                }
                if (mover == HEX_BLUE && blue_cnt >= HEX_N && blue_won_bitboard(blue_col)) {
                    __atomic_store_n(&w->pool[node_id].proven_winner, HEX_BLUE, __ATOMIC_RELEASE);
                    break;
                }
            }
            if (prev_v == 0u) break;
        }

        /* 2. Lock-free local Rollout (Save-Bridge + thread-local LGR1) */
        uint8_t winner = __atomic_load_n(&w->pool[node_id].proven_winner, __ATOMIC_RELAXED);
        if (winner == 0) {
            uint8_t current = w->pool[node_id].to_move;
            int n_lgr = 0;
            while (n_empty > 0) {
                int idx = -1;
                int forced = 0;
                if (last_idx >= 0) {
                    idx = save_bridge_reply(board, last_idx, current, use_edge3);
                    if (idx >= 0) {
                        forced = 1;
                    } else if (use_lgr && lgr_prob > 0.0f) {
                        int rep = (int)lgr1[current][last_idx];
                        if (rep >= 0 && board[rep] == HEX_EMPTY && rng_unit(rng) < lgr_prob) {
                            idx = rep;
                        }
                    }
                }
                if (idx < 0) {
                    int k = rng_randrange(rng, n_empty);
                    idx = (int)empties[k];
                }
                if (use_lgr && !forced && last_idx >= 0 && n_lgr < HEX_TOTAL) {
                    rollout_opp[n_lgr] = (int16_t)last_idx;
                    rollout_rep[n_lgr] = (int16_t)idx;
                    rollout_clr[n_lgr] = current;
                    n_lgr++;
                }

                n_empty--;
                int p = pos[idx];
                uint8_t tail = empties[n_empty];
                empties[p] = tail;
                pos[tail] = (int8_t)p;
                pos[idx] = -1;

                board[idx] = current;
                if (current == HEX_RED) {
                    int r = idx / HEX_N, q = idx % HEX_N;
                    red_row[r] |= (uint16_t)(1u << q);
                    if (!only_rand_amaf || !forced) {
                        if (idx < 64) red_lo |= (1ULL << idx);
                        else red_hi |= (1ULL << (idx - 64));
                    }
                    current = HEX_BLUE;
                } else {
                    if (!only_rand_amaf || !forced) {
                        if (idx < 64) blue_lo |= (1ULL << idx);
                        else blue_hi |= (1ULL << (idx - 64));
                    }
                    current = HEX_RED;
                }
                last_idx = idx;
            }
            winner = red_won_bitboard(red_row) ? HEX_RED : HEX_BLUE;

            if (use_lgr) {
                for (int i = 0; i < n_lgr; i++) {
                    uint8_t c = rollout_clr[i];
                    int16_t om = rollout_opp[i];
                    if (c == winner) lgr1[c][om] = rollout_rep[i];
                    else if (lgr1[c][om] == rollout_rep[i]) lgr1[c][om] = -1;
                }
            }
        }

        /* 3. Lock-free backprop along descent path (visits already incremented on descent!) */
        for (int d = depth - 1; d >= 0; d--) {
            int32_t cur_id = path[d];
            Node *cur = &w->pool[cur_id];
            int32_t pid = cur->parent;
            if (pid >= 0 && winner == w->pool[pid].to_move) {
                __atomic_fetch_add(&cur->wins, 1u, __ATOMIC_RELAXED);
            }

            if (__atomic_load_n(&cur->proven_winner, __ATOMIC_RELAXED) == 0 &&
                __atomic_load_n(&cur->expanded, __ATOMIC_ACQUIRE) &&
                __atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE) >= 0) {
                uint8_t to_m = cur->to_move;
                uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);
                int any_win = 0;
                int all_loss = (__atomic_load_n(&cur->untried_pos, __ATOMIC_RELAXED) >= cur->untried_len);
                int32_t ch = __atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE);
                while (ch >= 0) {
                    uint8_t pw = __atomic_load_n(&w->pool[ch].proven_winner, __ATOMIC_RELAXED);
                    if (pw == to_m) {
                        any_win = 1;
                        break;
                    }
                    if (pw != opp) all_loss = 0;
                    ch = __atomic_load_n(&w->pool[ch].next_sibling, __ATOMIC_ACQUIRE);
                }
                if (any_win) __atomic_store_n(&cur->proven_winner, to_m, __ATOMIC_RELEASE);
                else if (all_loss) __atomic_store_n(&cur->proven_winner, opp, __ATOMIC_RELEASE);
            }

            if (__atomic_load_n(&cur->expanded, __ATOMIC_ACQUIRE) &&
                __atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE) >= 0) {
                uint64_t m_lo = (cur->to_move == HEX_RED) ? red_lo : blue_lo;
                uint64_t m_hi = (cur->to_move == HEX_RED) ? red_hi : blue_hi;
                uint32_t won_u = (winner == cur->to_move) ? 1u : 0u;
                uint64_t amaf_inc = won_u ? ((1ULL << 32) | 1ULL) : 1ULL;
                if (d == 0) {
                    /* Accumulate root AMAF locally in L1 cache */
                    int32_t ch = __atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE);
                    while (ch >= 0) {
                        int m_idx = (int)w->pool[ch].move_idx;
                        int hit = (m_idx < 64) ? (int)((m_lo >> m_idx) & 1ULL)
                                               : (int)((m_hi >> (m_idx - 64)) & 1ULL);
                        if (hit) {
                            local_ramaf_v[m_idx]++;
                            local_ramaf_w[m_idx] += won_u;
                        }
                        ch = __atomic_load_n(&w->pool[ch].next_sibling, __ATOMIC_ACQUIRE);
                    }
                } else {
                    int32_t ch = __atomic_load_n(&cur->first_child, __ATOMIC_ACQUIRE);
                    while (ch >= 0) {
                        int m_idx = (int)w->pool[ch].move_idx;
                        int hit = (m_idx < 64) ? (int)((m_lo >> m_idx) & 1ULL)
                                               : (int)((m_hi >> (m_idx - 64)) & 1ULL);
                        if (hit) {
                            __atomic_fetch_add(&w->pool[ch].amaf_packed, amaf_inc, __ATOMIC_RELAXED);
                        }
                        ch = __atomic_load_n(&w->pool[ch].next_sibling, __ATOMIC_ACQUIRE);
                    }
                }
            }
        }
        iterations++;
        if (++flush_cnt >= 64) {
            flush_cnt = 0;
            int32_t ch = __atomic_load_n(&w->pool[root_id].first_child, __ATOMIC_ACQUIRE);
            while (ch >= 0) {
                int m_idx = (int)w->pool[ch].move_idx;
                uint32_t lv = local_ramaf_v[m_idx];
                if (lv) {
                    uint64_t inc = ((uint64_t)local_ramaf_w[m_idx] << 32) | (uint64_t)lv;
                    __atomic_fetch_add(&w->pool[ch].amaf_packed, inc, __ATOMIC_RELAXED);
                    local_ramaf_v[m_idx] = 0u;
                    local_ramaf_w[m_idx] = 0u;
                }
                ch = __atomic_load_n(&w->pool[ch].next_sibling, __ATOMIC_ACQUIRE);
            }
        }
    }
    /* Final flush of thread-local root AMAF */
    {
        int32_t ch = __atomic_load_n(&w->pool[root_id].first_child, __ATOMIC_ACQUIRE);
        while (ch >= 0) {
            int m_idx = (int)w->pool[ch].move_idx;
            uint32_t lv = local_ramaf_v[m_idx];
            if (lv) {
                uint64_t inc = ((uint64_t)local_ramaf_w[m_idx] << 32) | (uint64_t)lv;
                __atomic_fetch_add(&w->pool[ch].amaf_packed, inc, __ATOMIC_RELAXED);
                local_ramaf_v[m_idx] = 0u;
                local_ramaf_w[m_idx] = 0u;
            }
            ch = __atomic_load_n(&w->pool[ch].next_sibling, __ATOMIC_ACQUIRE);
        }
    }
    t->iterations = iterations;
}

#ifdef _WIN32
static DWORD WINAPI shared_thread_entry(LPVOID arg) {
    run_shared_task((SharedTask *)arg);
    return 0;
}
#else
static void *shared_thread_entry(void *arg) {
    run_shared_task((SharedTask *)arg);
    return NULL;
}
#endif

/* --------------------- Subtree Reuse & Root Seeding ---------------------- */

static int32_t try_reuse_subtree(WorkerArena *w,
                                 const uint8_t *hist_moves,
                                 const uint8_t *hist_colors,
                                 int hist_len,
                                 uint8_t player) {
    if (w->root_idx < 0 || w->cached_hist_len < 0) return -1;
    if (w->pool_used > (w->pool_cap * 3) / 4 || w->untried_used > (w->untried_cap * 3) / 4) {
        return -1;
    }
    int delta = hist_len - w->cached_hist_len;
    if (delta < 0 || delta > 2) return -1;
    for (int i = 0; i < w->cached_hist_len; i++) {
        if (hist_moves[i] != w->cached_hist_moves[i] || hist_colors[i] != w->cached_hist_colors[i]) {
            return -1;
        }
    }
    int32_t cur = w->root_idx;
    if (delta == 0) {
        if (w->cached_player != player) return -1;
    } else {
        for (int i = w->cached_hist_len; i < hist_len; i++) {
            if (w->pool[cur].to_move != hist_colors[i]) return -1;
            cur = find_child(w, cur, (int)hist_moves[i]);
            if (cur < 0) return -1;
        }
        if (w->pool[cur].to_move != player) return -1;
    }
    w->pool[cur].parent = -1;
    return cur;
}

static void seed_root(WorkerArena *w, int32_t root_id,
                      const uint8_t board[HEX_TOTAL],
                      const int32_t *cand_moves,
                      const float *cand_priors,
                      const float *cand_probs,
                      int n_cands,
                      int restrict_to_cands,
                      float prior_visits) {
    uint8_t next_player = (uint8_t)(w->pool[root_id].to_move == HEX_RED ? HEX_BLUE : HEX_RED);
    uint8_t allowed[HEX_TOTAL];
    memset(allowed, 0, sizeof(allowed));

    for (int i = 0; i < n_cands; i++) {
        int mv = cand_moves[i];
        if (mv < 0 || mv >= HEX_TOTAL || board[mv] != HEX_EMPTY) continue;
        allowed[mv] = 1;
        float pv = prior_visits;
        float pprob = cand_priors[i];
        float raw_prob = cand_probs ? cand_probs[i] : pprob;
        int32_t cid = find_child(w, root_id, mv);
        if (cid < 0) {
            cid = alloc_node(w, next_player, (int16_t)mv, root_id, pv, pv * pprob, raw_prob);
            if (cid < 0) break;
            w->pool[cid].next_sibling = w->pool[root_id].first_child;
            w->pool[root_id].first_child = cid;
            w->pool[root_id].n_children++;
        } else {
            w->pool[cid].parent = root_id;
            w->pool[cid].prior_visits = pv;
            w->pool[cid].prior_wins = pv * pprob;
            w->pool[cid].prior_prob = raw_prob;
        }
    }

    if (restrict_to_cands && n_cands > 0) {
        int32_t prev = -1;
        int32_t cid = w->pool[root_id].first_child;
        uint8_t count = 0;
        while (cid >= 0) {
            int32_t nxt = w->pool[cid].next_sibling;
            if (!allowed[w->pool[cid].move_idx]) {
                if (prev < 0) w->pool[root_id].first_child = nxt;
                else w->pool[prev].next_sibling = nxt;
            } else {
                prev = cid;
                count++;
            }
            cid = nxt;
        }
        w->pool[root_id].n_children = count;
    }

    w->pool[root_id].untried_len = 0;
    w->pool[root_id].untried_pos = 0;
    w->pool[root_id].expanded = 1;
}

/* --------------------- Single-Worker Search Routine ---------------------- */

typedef struct {
    WorkerArena *worker;
    const uint8_t *base_board;
    const uint8_t *base_empties;
    const int8_t *base_pos;
    const uint16_t *base_red_row;
    const uint16_t *base_blue_col;
    int base_n_empty;
    int base_red_cnt;
    int base_blue_cnt;
    int base_last_idx;
    int base_prev_own[3];
    uint8_t player_to_move;
    const SearchParams *sp;
    double deadline;
    volatile int32_t *cancel_flag;
    volatile int32_t *shared_stop;
    int32_t root_id;
    int32_t iterations;
    uint32_t out_visits[HEX_TOTAL];
    float out_wins[HEX_TOTAL];
    uint8_t out_proven[HEX_TOTAL];
    uint8_t root_proven;
} WorkerTask;

static void run_worker_task(WorkerTask *t) {
    WorkerArena *w = t->worker;
    const SearchParams *sp = t->sp;
    int32_t root_id = t->root_id;
    uint8_t player_to_move = t->player_to_move;

    int32_t iterations = 0;
    int32_t min_iters = sp->min_iterations > 0 ? sp->min_iterations : 1;
    int use_edge3 = sp->use_edge3_rollout;
    int use_lgr = sp->use_lgr;
    float lgr_prob = sp->lgr_prob;
    int use_lgr2 = sp->use_lgr2;
    float lgr2_prob = sp->lgr2_prob;
    int pw_base = sp->pw_base;
    float pw_coeff = sp->pw_coeff;
    int expand_thr = sp->expand_threshold;
    int only_rand_amaf = sp->use_amaf_only_random;
    int stop_proven = sp->stop_on_root_proven;
    double deadline = t->deadline;

    uint8_t board[HEX_TOTAL];
    uint8_t empties[HEX_TOTAL];
    int8_t pos[HEX_TOTAL];
    uint16_t red_row[HEX_N];
    uint16_t blue_col[HEX_N];
    int16_t rollout_opp[HEX_TOTAL];
    int16_t rollout_prev_own[HEX_TOTAL];
    int16_t rollout_rep[HEX_TOTAL];
    uint8_t rollout_clr[HEX_TOTAL];

    while (1) {
        if (iterations >= min_iters) {
            if ((iterations & 63) == 0) {
                if (hex_now_sec() >= deadline) break;
                if (t->cancel_flag && *t->cancel_flag) break;
                if (t->shared_stop && *t->shared_stop) break;
            }
        }
        if (stop_proven && w->pool[root_id].proven_winner == player_to_move) {
            if (t->shared_stop) *t->shared_stop = 1;
            break;
        }
        if (w->pool_used >= w->pool_cap - 4) break;

        memcpy(board, t->base_board, HEX_TOTAL);
        memcpy(empties, t->base_empties, HEX_TOTAL);
        memcpy(pos, t->base_pos, HEX_TOTAL);
        memcpy(red_row, t->base_red_row, sizeof(red_row));
        memcpy(blue_col, t->base_blue_col, sizeof(blue_col));

        int n_empty = t->base_n_empty;
        int red_cnt = t->base_red_cnt;
        int blue_cnt = t->base_blue_cnt;
        int last_idx = t->base_last_idx;
        int prev_own[3] = {0, t->base_prev_own[1], t->base_prev_own[2]};

        uint64_t red_lo = 0, red_hi = 0;
        uint64_t blue_lo = 0, blue_hi = 0;

        /* 1. Selection & Progressive Widening */
        int32_t node_id = root_id;
        while (w->pool[node_id].proven_winner == 0 && n_empty > 0) {
            Node *cur = &w->pool[node_id];
            if (!cur->expanded) {
                if ((int)cur->visits >= expand_thr) {
                    expand_internal_node(w, node_id, board, empties, n_empty, last_idx, sp);
                    cur = &w->pool[node_id];
                } else {
                    break;
                }
            }

            int32_t cid = -1;
            if (cur->untried_pos < cur->untried_len) {
                int max_ch = pw_base + (int)(pw_coeff * sqrtf((float)(cur->visits + 1u)));
                if ((int)cur->n_children < max_ch) {
                    cid = widen_node(w, node_id);
                } else {
                    cid = select_rave_child(w, node_id, sp, node_id == root_id);
                }
            } else if (cur->first_child >= 0) {
                cid = select_rave_child(w, node_id, sp, node_id == root_id);
            } else {
                break;
            }
            if (cid < 0) break;

            uint8_t mover = w->pool[node_id].to_move;
            int idx = (int)w->pool[cid].move_idx;
            int r = idx / HEX_N, q = idx % HEX_N;

            n_empty--;
            int p = pos[idx];
            uint8_t tail = empties[n_empty];
            empties[p] = tail;
            pos[tail] = (int8_t)p;
            pos[idx] = -1;

            board[idx] = mover;
            if (mover == HEX_RED) {
                red_cnt++;
                red_row[r] |= (uint16_t)(1u << q);
                if (idx < 64) red_lo |= (1ULL << idx);
                else red_hi |= (1ULL << (idx - 64));
            } else {
                blue_cnt++;
                blue_col[q] |= (uint16_t)(1u << r);
                if (idx < 64) blue_lo |= (1ULL << idx);
                else blue_hi |= (1ULL << (idx - 64));
            }

            prev_own[mover] = idx;
            last_idx = idx;
            node_id = cid;

            if (w->pool[node_id].proven_winner == 0) {
                if (mover == HEX_RED && red_cnt >= HEX_N && red_won_bitboard(red_row)) {
                    w->pool[node_id].proven_winner = HEX_RED;
                    break;
                }
                if (mover == HEX_BLUE && blue_cnt >= HEX_N && blue_won_bitboard(blue_col)) {
                    w->pool[node_id].proven_winner = HEX_BLUE;
                    break;
                }
            }
            if (w->pool[node_id].visits == 0) break;
        }

        /* 2. Rollout (Save-Bridge + LGRF-2 + LGRF-1) */
        uint8_t winner;
        if (w->pool[node_id].proven_winner != 0) {
            winner = w->pool[node_id].proven_winner;
        } else {
            uint8_t current = w->pool[node_id].to_move;
            int n_lgr = 0;
            while (n_empty > 0) {
                int idx = -1;
                int forced = 0;
                int po = prev_own[current];
                if (last_idx >= 0) {
                    idx = save_bridge_reply(board, last_idx, current, use_edge3);
                    if (idx >= 0) {
                        forced = 1;
                    } else {
                        if (use_lgr2 && lgr2_prob > 0.0f && po >= 0) {
                            int rep2 = (int)w->lgr2[current][po][last_idx];
                            if (rep2 >= 0 && board[rep2] == HEX_EMPTY && rng_unit(&w->rng) < lgr2_prob) {
                                idx = rep2;
                            }
                        }
                        if (idx < 0 && use_lgr && lgr_prob > 0.0f) {
                            int rep = (int)w->lgr1[current][last_idx];
                            if (rep >= 0 && board[rep] == HEX_EMPTY && rng_unit(&w->rng) < lgr_prob) {
                                idx = rep;
                            }
                        }
                    }
                }
                if (idx < 0) {
                    int k = rng_randrange(&w->rng, n_empty);
                    idx = (int)empties[k];
                }
                if ((use_lgr || use_lgr2) && !forced && last_idx >= 0 && n_lgr < HEX_TOTAL) {
                    rollout_opp[n_lgr] = (int16_t)last_idx;
                    rollout_prev_own[n_lgr] = (int16_t)po;
                    rollout_rep[n_lgr] = (int16_t)idx;
                    rollout_clr[n_lgr] = current;
                    n_lgr++;
                }

                n_empty--;
                int p = pos[idx];
                uint8_t tail = empties[n_empty];
                empties[p] = tail;
                pos[tail] = (int8_t)p;
                pos[idx] = -1;

                board[idx] = current;
                prev_own[current] = idx;
                if (current == HEX_RED) {
                    int r = idx / HEX_N, q = idx % HEX_N;
                    red_row[r] |= (uint16_t)(1u << q);
                    if (!only_rand_amaf || !forced) {
                        if (idx < 64) red_lo |= (1ULL << idx);
                        else red_hi |= (1ULL << (idx - 64));
                    }
                    current = HEX_BLUE;
                } else {
                    if (!only_rand_amaf || !forced) {
                        if (idx < 64) blue_lo |= (1ULL << idx);
                        else blue_hi |= (1ULL << (idx - 64));
                    }
                    current = HEX_RED;
                }
                last_idx = idx;
            }
            winner = red_won_bitboard(red_row) ? HEX_RED : HEX_BLUE;

            if (use_lgr || use_lgr2) {
                for (int i = 0; i < n_lgr; i++) {
                    uint8_t c = rollout_clr[i];
                    int16_t om = rollout_opp[i];
                    int16_t pom = rollout_prev_own[i];
                    int16_t rep = rollout_rep[i];
                    if (c == winner) {
                        if (use_lgr) w->lgr1[c][om] = rep;
                        if (use_lgr2 && pom >= 0) w->lgr2[c][pom][om] = rep;
                    } else {
                        if (use_lgr && w->lgr1[c][om] == rep) w->lgr1[c][om] = -1;
                        if (use_lgr2 && pom >= 0 && w->lgr2[c][pom][om] == rep) {
                            w->lgr2[c][pom][om] = -1;
                        }
                    }
                }
            }
        }

        /* 3. Backpropagation (MC + AMAF/RAVE + MCTS-Solver) */
        int32_t cur_id = node_id;
        while (cur_id >= 0) {
            Node *cur = &w->pool[cur_id];
            cur->visits++;
            int32_t pid = cur->parent;
            if (pid >= 0 && winner == w->pool[pid].to_move) {
                cur->wins += 1u;
            }

            if (cur->proven_winner == 0 && cur->expanded && cur->first_child >= 0) {
                uint8_t to_m = cur->to_move;
                uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);
                int any_win = 0;
                int all_loss = (cur->untried_pos >= cur->untried_len);
                int32_t ch = cur->first_child;
                while (ch >= 0) {
                    uint8_t pw = w->pool[ch].proven_winner;
                    if (pw == to_m) {
                        any_win = 1;
                        break;
                    }
                    if (pw != opp) all_loss = 0;
                    ch = w->pool[ch].next_sibling;
                }
                if (any_win) cur->proven_winner = to_m;
                else if (all_loss) cur->proven_winner = opp;
            }

            if (cur->expanded && cur->first_child >= 0) {
                uint64_t m_lo = (cur->to_move == HEX_RED) ? red_lo : blue_lo;
                uint64_t m_hi = (cur->to_move == HEX_RED) ? red_hi : blue_hi;
                uint64_t amaf_inc = (winner == cur->to_move) ? ((1ULL << 32) | 1ULL) : 1ULL;
                int32_t ch = cur->first_child;
                while (ch >= 0) {
                    int m_idx = (int)w->pool[ch].move_idx;
                    int hit = (m_idx < 64) ? (int)((m_lo >> m_idx) & 1ULL)
                                           : (int)((m_hi >> (m_idx - 64)) & 1ULL);
                    if (hit) {
                        w->pool[ch].amaf_packed += amaf_inc;
                    }
                    ch = w->pool[ch].next_sibling;
                }
            }
            cur_id = pid;
        }
        iterations++;
    }

    t->iterations = iterations;
    t->root_proven = w->pool[root_id].proven_winner;
    memset(t->out_visits, 0, sizeof(t->out_visits));
    memset(t->out_wins, 0, sizeof(t->out_wins));
    memset(t->out_proven, 0, sizeof(t->out_proven));
    int32_t ch = w->pool[root_id].first_child;
    while (ch >= 0) {
        int mv = (int)w->pool[ch].move_idx;
        if (mv >= 0 && mv < HEX_TOTAL) {
            t->out_visits[mv] = w->pool[ch].visits;
            t->out_wins[mv] = (float)w->pool[ch].wins;
            t->out_proven[mv] = w->pool[ch].proven_winner;
        }
        ch = w->pool[ch].next_sibling;
    }
}

#ifdef _WIN32
static DWORD WINAPI worker_thread_entry(LPVOID arg) {
    run_worker_task((WorkerTask *)arg);
    return 0;
}
#else
static void *worker_thread_entry(void *arg) {
    run_worker_task((WorkerTask *)arg);
    return NULL;
}
#endif

/* ----------------------------- Direct VC Query API ----------------------- */

HEX_API int hex_mcts_vc_query(
    HexMCTSEngine *e,
    const uint8_t *board_in,
    uint8_t player_to_move,
    double time_limit_ms,
    uint8_t *out_dead,
    uint8_t *out_mustplay,
    int32_t *out_meta /* [0]=self_vc, [1]=self_sc, [2]=self_win_move, [3]=opp_vc, [4]=opp_sc, [5]=mustplay_cnt */
) {
    if (!e || !board_in || !out_meta) return -1;
    init_tables();
    uint8_t board[HEX_TOTAL];
    memcpy(board, board_in, HEX_TOTAL);
    uint8_t dead[HEX_TOTAL], cap_for[3][HEX_TOTAL];
    int8_t cap_partner[3][HEX_TOTAL];
    hex_analyze_inferior(board, dead, cap_for, cap_partner);
    if (out_dead) memcpy(out_dead, dead, HEX_TOTAL);

    double budget_sec = (time_limit_ms > 0.5 ? time_limit_ms : 0.5) * 0.001;
    uint8_t opp = (uint8_t)(player_to_move == HEX_RED ? HEX_BLUE : HEX_RED);
    VCResult self_vc = hex_vc_solve(e->vc_ws, board, dead, player_to_move, budget_sec * 0.55);
    VCResult opp_vc = hex_vc_solve(e->vc_ws, board, dead, opp, budget_sec * 0.45);

    int mp_cnt = 0;
    if (out_mustplay) {
        memset(out_mustplay, 0, HEX_TOTAL);
        if (opp_vc.has_sc_win) {
            for (int i = 0; i < HEX_TOTAL; i++) {
                if (board[i] == HEX_EMPTY && b121_test(opp_vc.mustplay, i)) {
                    out_mustplay[i] = 1;
                    mp_cnt++;
                }
            }
        }
    }
    out_meta[0] = self_vc.has_vc_win;
    out_meta[1] = self_vc.has_sc_win;
    out_meta[2] = self_vc.win_move;
    out_meta[3] = opp_vc.has_vc_win;
    out_meta[4] = opp_vc.has_sc_win;
    out_meta[5] = mp_cnt;
    return 0;
}

/* ----------------------------- Main Search API --------------------------- */

/*
 * out_meta[0]=total_root_visits, out_meta[1]=new_iters,
 * out_meta[2]=reused_visits,     out_meta[3]=root_proven_winner,
 * out_meta[4]=threads_used,      out_meta[5]=vc_flags,
 * out_meta[6]=dead_count,        out_meta[7]=mustplay_size.
 */
HEX_API int hex_mcts_search(
    HexMCTSEngine *e,
    const uint8_t *board_in,
    uint8_t player_to_move,
    const uint8_t *hist_moves,
    const uint8_t *hist_colors,
    int32_t hist_len,
    const int32_t *cand_moves,
    const float *cand_priors,
    const float *cand_probs,
    int32_t n_cands,
    int32_t restrict_to_cands,
    double time_limit_sec,
    const SearchParams *sp,
    volatile int32_t *cancel_flag,
    uint32_t *out_visits,
    float *out_wins,
    uint8_t *out_proven,
    int32_t *out_meta
) {
    if (!e || !board_in || !sp || !out_visits || !out_wins || !out_proven || !out_meta) {
        return -1;
    }
    init_tables();
    e->search_seq++;

    double started = hex_now_sec();
    double deadline = started + ((time_limit_sec > 0.001) ? time_limit_sec : 0.001);

    uint8_t base_board[HEX_TOTAL];
    uint8_t base_empties[HEX_TOTAL];
    int8_t base_pos[HEX_TOTAL];
    uint16_t base_red_row[HEX_N];
    uint16_t base_blue_col[HEX_N];
    memset(base_red_row, 0, sizeof(base_red_row));
    memset(base_blue_col, 0, sizeof(base_blue_col));

    int base_n_empty = 0;
    int base_red_cnt = 0;
    int base_blue_cnt = 0;
    for (int i = 0; i < HEX_TOTAL; i++) {
        uint8_t v = board_in[i];
        base_board[i] = v;
        if (v == HEX_EMPTY) {
            base_pos[i] = (int8_t)base_n_empty;
            base_empties[base_n_empty++] = (uint8_t)i;
        } else {
            base_pos[i] = -1;
            int r = i / HEX_N, q = i % HEX_N;
            if (v == HEX_RED) {
                base_red_cnt++;
                base_red_row[r] |= (uint16_t)(1u << q);
            } else {
                base_blue_cnt++;
                base_blue_col[q] |= (uint16_t)(1u << r);
            }
        }
    }
    int base_last_idx = (hist_len > 0 && hist_moves) ? (int)hist_moves[hist_len - 1] : -1;
    int base_prev_own[3] = {0, -1, -1};
    if (hist_moves && hist_colors && hist_len > 0) {
        for (int i = hist_len - 1; i >= 0; i--) {
            uint8_t c = hist_colors[i];
            if ((c == HEX_RED || c == HEX_BLUE) && base_prev_own[c] < 0) {
                base_prev_own[c] = (int)hist_moves[i];
                if (base_prev_own[HEX_RED] >= 0 && base_prev_own[HEX_BLUE] >= 0) break;
            }
        }
    }

    int vc_flags = 0;
    int dead_count = 0;
    int mustplay_size = 0;
    uint8_t dead_mask[HEX_TOTAL];
    uint8_t cap_for[3][HEX_TOTAL];
    int8_t cap_partner[3][HEX_TOTAL];
    memset(dead_mask, 0, sizeof(dead_mask));

    /* Inferior cell analysis & H-Search VC/SC proof / Mustplay restriction */
    int eff_cands[HEX_TOTAL];
    float eff_priors[HEX_TOTAL];
    float eff_probs[HEX_TOTAL];
    int eff_n_cands = 0;
    int eff_restrict = restrict_to_cands;

    int copy_n = n_cands < HEX_TOTAL ? n_cands : HEX_TOTAL;
    for (int i = 0; i < copy_n; i++) {
        eff_cands[i] = cand_moves[i];
        eff_priors[i] = cand_priors[i];
        eff_probs[i] = cand_probs ? cand_probs[i] : cand_priors[i];
        eff_n_cands++;
    }

    int n_stones = base_red_cnt + base_blue_cnt;
    if (sp->use_inferior_fill || (sp->use_hsearch_vc && sp->stop_on_root_proven)) {
        hex_analyze_inferior(base_board, dead_mask, cap_for, cap_partner);
        for (int i = 0; i < HEX_TOTAL; i++) {
            if (dead_mask[i]) dead_count++;
        }
    }

    if (sp->use_hsearch_vc && sp->stop_on_root_proven && n_stones >= 8 && base_n_empty > 1) {
        double rem = deadline - hex_now_sec();
        double vc_budget = (sp->vc_time_ms > 0.0f ? (double)sp->vc_time_ms * 0.001 : 0.008);
        if (vc_budget > rem * 0.20) vc_budget = rem * 0.20;
        if (vc_budget >= 0.0015) {
            VCResult self_vc = hex_vc_solve(e->vc_ws, base_board, dead_mask,
                                            player_to_move, vc_budget * 0.55);
            if (self_vc.has_vc_win) vc_flags |= 4;
            if (self_vc.has_sc_win && self_vc.win_move >= 0 &&
                base_board[self_vc.win_move] == HEX_EMPTY) {
                /* Wait: respect danger restriction? A true proven 1-move VC win beats any opp threat
                   unless opp wins in 1 move (checked before calling native search in HybridAI). */
                vc_flags |= 1;
                memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
                memset(out_wins, 0, HEX_TOTAL * sizeof(float));
                memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));
                out_visits[self_vc.win_move] = 1;
                out_wins[self_vc.win_move] = 1.0f;
                out_proven[self_vc.win_move] = player_to_move;
                out_meta[0] = 1;
                out_meta[1] = 1;
                out_meta[2] = 0;
                out_meta[3] = (int32_t)player_to_move;
                out_meta[4] = 1;
                out_meta[5] = vc_flags;
                out_meta[6] = dead_count;
                out_meta[7] = 1;
                return 0;
            }
            uint8_t opp = (uint8_t)(player_to_move == HEX_RED ? HEX_BLUE : HEX_RED);
            rem = deadline - hex_now_sec();
            double opp_budget = vc_budget * 0.45;
            if (opp_budget > rem * 0.12) opp_budget = rem * 0.12;
            if (opp_budget >= 0.001) {
                VCResult opp_vc = hex_vc_solve(e->vc_ws, base_board, dead_mask, opp, opp_budget);
                if (opp_vc.has_vc_win) vc_flags |= 8;
                if (opp_vc.has_sc_win) {
                    int mp_cands[HEX_TOTAL];
                    float mp_priors[HEX_TOTAL];
                    float mp_probs[HEX_TOTAL];
                    int mp_n = 0;
                    for (int i = 0; i < eff_n_cands; i++) {
                        int mv = eff_cands[i];
                        if (mv >= 0 && mv < HEX_TOTAL && base_board[mv] == HEX_EMPTY &&
                            b121_test(opp_vc.mustplay, mv)) {
                            mp_cands[mp_n] = mv;
                            mp_priors[mp_n] = eff_priors[i];
                            mp_probs[mp_n] = eff_probs[i];
                            mp_n++;
                        }
                    }
                    if (mp_n == 0) {
                        for (int mv = 0; mv < HEX_TOTAL; mv++) {
                            if (base_board[mv] == HEX_EMPTY && b121_test(opp_vc.mustplay, mv)) {
                                mp_cands[mp_n] = mv;
                                mp_priors[mp_n] = 0.5f;
                                mp_probs[mp_n] = 0.01f;
                                mp_n++;
                            }
                        }
                    }
                    if (mp_n > 0 && mp_n < eff_n_cands) {
                        memcpy(eff_cands, mp_cands, (size_t)mp_n * sizeof(int));
                        memcpy(eff_priors, mp_priors, (size_t)mp_n * sizeof(float));
                        memcpy(eff_probs, mp_probs, (size_t)mp_n * sizeof(float));
                        eff_n_cands = mp_n;
                        eff_restrict = 1;
                        mustplay_size = mp_n;
                        vc_flags |= 2;
                    }
                }
            }
        }
    }

    /* Fast check: in shared tree mode, root0->visits was not incremented per-iter */
    WorkerArena *w0 = &e->workers[0];
    int32_t root0 = -1;
    int32_t reused_visits = 0;
    if (hist_moves && hist_colors && hist_len >= 0 && hist_len <= HEX_TOTAL) {
        root0 = try_reuse_subtree(w0, hist_moves, hist_colors, hist_len, player_to_move);
    }
    if (root0 < 0) {
        w0->pool_used = 0;
        w0->untried_used = 0;
        root0 = alloc_node(w0, player_to_move, -1, -1, 0.0f, 0.0f, 0.0f);
        if (hist_len == 0) reset_lgr(w0);
    } else {
        reused_visits = (int32_t)w0->pool[root0].visits;
    }
    w0->root_idx = root0;
    seed_root(w0, root0, base_board, eff_cands, eff_priors, eff_probs,
              eff_n_cands, eff_restrict, sp->prior_visits);

    if (base_n_empty == 0 || w0->pool[root0].first_child < 0) {
        memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
        memset(out_wins, 0, HEX_TOTAL * sizeof(float));
        memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));
        out_meta[0] = (int32_t)w0->pool[root0].visits;
        out_meta[1] = 0;
        out_meta[2] = reused_visits;
        out_meta[3] = (int32_t)w0->pool[root0].proven_winner;
        out_meta[4] = 1;
        out_meta[5] = vc_flags;
        out_meta[6] = dead_count;
        out_meta[7] = mustplay_size;
        return 0;
    }

    int req_threads = sp->num_threads;
    if (req_threads <= 0) req_threads = hex_default_threads();
    if (req_threads > MAX_WORKERS) req_threads = MAX_WORKERS;
    /* Do not spawn extra threads for trivial tiny budgets (< 25 ms) or 1 candidate */
    if (deadline - hex_now_sec() < 0.025 || eff_n_cands <= 1) {
        req_threads = 1;
    }

    /* Fast MoHex 2.0 Shared-Tree + Virtual Loss path for multi-threading */
    if (req_threads > 1 && sp->use_shared_tree) {
        volatile int32_t shared_stop = 0;
        SharedTask stasks[MAX_WORKERS];
        memset(stasks, 0, sizeof(stasks));
        for (int t = 0; t < req_threads; t++) {
            uint64_t tseed = e->base_seed ^ (e->search_seq * 0xd1b54a32d192ed03ULL) ^
                             ((uint64_t)(t + 1) * 0x9e3779b97f4a7c15ULL);
            rng_seed(&e->shared_rng[t], tseed);
            if (hist_len == 0) memset(e->shared_lgr1[t], -1, sizeof(e->shared_lgr1[t]));
            stasks[t].engine = e;
            stasks[t].worker_id = t;
            stasks[t].base_board = base_board;
            stasks[t].base_empties = base_empties;
            stasks[t].base_pos = base_pos;
            stasks[t].base_red_row = base_red_row;
            stasks[t].base_blue_col = base_blue_col;
            stasks[t].base_n_empty = base_n_empty;
            stasks[t].base_red_cnt = base_red_cnt;
            stasks[t].base_blue_cnt = base_blue_cnt;
            stasks[t].base_last_idx = base_last_idx;
            stasks[t].player_to_move = player_to_move;
            stasks[t].sp = sp;
            stasks[t].deadline = deadline;
            stasks[t].cancel_flag = cancel_flag;
            stasks[t].shared_stop = &shared_stop;
            stasks[t].root_id = root0;
        }
#ifdef _WIN32
        HANDLE shandles[MAX_WORKERS];
        for (int t = 1; t < req_threads; t++) {
            shandles[t] = CreateThread(NULL, 0, shared_thread_entry, &stasks[t], 0, NULL);
        }
        run_shared_task(&stasks[0]);
        for (int t = 1; t < req_threads; t++) {
            if (shandles[t] != NULL) {
                WaitForSingleObject(shandles[t], INFINITE);
                CloseHandle(shandles[t]);
            } else {
                run_shared_task(&stasks[t]);
            }
        }
#else
        pthread_t sths[MAX_WORKERS];
        int sok[MAX_WORKERS];
        memset(sok, 0, sizeof(sok));
        for (int t = 1; t < req_threads; t++) {
            if (pthread_create(&sths[t], NULL, shared_thread_entry, &stasks[t]) == 0) sok[t] = 1;
        }
        run_shared_task(&stasks[0]);
        for (int t = 1; t < req_threads; t++) {
            if (sok[t]) pthread_join(sths[t], NULL);
            else run_shared_task(&stasks[t]);
        }
#endif
        if (hist_moves && hist_colors && hist_len >= 0 && hist_len <= HEX_TOTAL) {
            if (hist_len > 0) {
                memcpy(w0->cached_hist_moves, hist_moves, (size_t)hist_len);
                memcpy(w0->cached_hist_colors, hist_colors, (size_t)hist_len);
            }
            w0->cached_hist_len = hist_len;
            w0->cached_player = player_to_move;
        }

        memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
        memset(out_wins, 0, HEX_TOTAL * sizeof(float));
        memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));
        int32_t ch = w0->pool[root0].first_child;
        while (ch >= 0) {
            int mv = (int)w0->pool[ch].move_idx;
            if (mv >= 0 && mv < HEX_TOTAL) {
                out_visits[mv] = w0->pool[ch].visits;
                out_wins[mv] = (float)w0->pool[ch].wins;
                out_proven[mv] = w0->pool[ch].proven_winner;
            }
            ch = w0->pool[ch].next_sibling;
        }
        int32_t total_iters = 0;
        for (int t = 0; t < req_threads; t++) total_iters += stasks[t].iterations;
        w0->pool[root0].visits += (uint32_t)total_iters;
        out_meta[0] = (int32_t)w0->pool[root0].visits;
        out_meta[1] = total_iters;
        out_meta[2] = reused_visits;
        out_meta[3] = (int32_t)w0->pool[root0].proven_winner;
        out_meta[4] = req_threads;
        out_meta[5] = vc_flags;
        out_meta[6] = dead_count;
        out_meta[7] = mustplay_size;
        return 0;
    }

    int n_threads = ensure_workers(e, req_threads);

    volatile int32_t shared_stop = 0;
    WorkerTask tasks[MAX_WORKERS];
    memset(tasks, 0, sizeof(tasks));

    tasks[0].worker = w0;
    tasks[0].base_board = base_board;
    tasks[0].base_empties = base_empties;
    tasks[0].base_pos = base_pos;
    tasks[0].base_red_row = base_red_row;
    tasks[0].base_blue_col = base_blue_col;
    tasks[0].base_n_empty = base_n_empty;
    tasks[0].base_red_cnt = base_red_cnt;
    tasks[0].base_blue_cnt = base_blue_cnt;
    tasks[0].base_last_idx = base_last_idx;
    tasks[0].base_prev_own[1] = base_prev_own[1];
    tasks[0].base_prev_own[2] = base_prev_own[2];
    tasks[0].player_to_move = player_to_move;
    tasks[0].sp = sp;
    tasks[0].deadline = deadline;
    tasks[0].cancel_flag = cancel_flag;
    tasks[0].shared_stop = &shared_stop;
    tasks[0].root_id = root0;

    for (int t = 1; t < n_threads; t++) {
        WorkerArena *wt = &e->workers[t];
        wt->pool_used = 0;
        wt->untried_used = 0;
        int32_t rt = alloc_node(wt, player_to_move, -1, -1, 0.0f, 0.0f, 0.0f);
        if (hist_len == 0) reset_lgr(wt);
        uint64_t turn_seed = e->base_seed ^ (e->search_seq * 0xd1b54a32d192ed03ULL) ^
                             ((uint64_t)t * 0x9e3779b97f4a7c15ULL);
        rng_seed(&wt->rng, turn_seed);
        wt->root_idx = rt;
        seed_root(wt, rt, base_board, eff_cands, eff_priors, eff_probs,
                  eff_n_cands, eff_restrict, sp->prior_visits);
        tasks[t] = tasks[0];
        tasks[t].worker = wt;
        tasks[t].root_id = rt;
    }

#ifdef _WIN32
    HANDLE handles[MAX_WORKERS];
    int spawned = 0;
    for (int t = 1; t < n_threads; t++) {
        handles[t] = CreateThread(NULL, 0, worker_thread_entry, &tasks[t], 0, NULL);
        if (handles[t] != NULL) spawned++;
    }
    run_worker_task(&tasks[0]);
    for (int t = 1; t < n_threads; t++) {
        if (handles[t] != NULL) {
            WaitForSingleObject(handles[t], INFINITE);
            CloseHandle(handles[t]);
        } else {
            run_worker_task(&tasks[t]);
        }
    }
    (void)spawned;
#else
    pthread_t ths[MAX_WORKERS];
    int started_ok[MAX_WORKERS];
    memset(started_ok, 0, sizeof(started_ok));
    for (int t = 1; t < n_threads; t++) {
        if (pthread_create(&ths[t], NULL, worker_thread_entry, &tasks[t]) == 0) {
            started_ok[t] = 1;
        }
    }
    run_worker_task(&tasks[0]);
    for (int t = 1; t < n_threads; t++) {
        if (started_ok[t]) pthread_join(ths[t], NULL);
        else run_worker_task(&tasks[t]);
    }
#endif

    /* Persist history on master worker for next-turn subtree reuse */
    if (hist_moves && hist_colors && hist_len >= 0 && hist_len <= HEX_TOTAL) {
        if (hist_len > 0) {
            memcpy(w0->cached_hist_moves, hist_moves, (size_t)hist_len);
            memcpy(w0->cached_hist_colors, hist_colors, (size_t)hist_len);
        }
        w0->cached_hist_len = hist_len;
        w0->cached_player = player_to_move;
    }

    /* Aggregate root statistics across all worker trees */
    memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
    memset(out_wins, 0, HEX_TOTAL * sizeof(float));
    memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));

    uint8_t opp = (uint8_t)(player_to_move == HEX_RED ? HEX_BLUE : HEX_RED);
    uint8_t saw_worker_mv[HEX_TOTAL];
    uint8_t all_lost_mv[HEX_TOTAL];
    memset(saw_worker_mv, 0, sizeof(saw_worker_mv));
    memset(all_lost_mv, 1, sizeof(all_lost_mv));

    int32_t total_iters = 0;
    int32_t total_root_visits = reused_visits;
    uint8_t agg_root_proven = 0;

    for (int t = 0; t < n_threads; t++) {
        total_iters += tasks[t].iterations;
        if (tasks[t].root_proven == player_to_move) agg_root_proven = player_to_move;
        else if (tasks[t].root_proven == opp && agg_root_proven == 0) agg_root_proven = opp;
        for (int mv = 0; mv < HEX_TOTAL; mv++) {
            uint32_t v = tasks[t].out_visits[mv];
            uint8_t pv = tasks[t].out_proven[mv];
            if (v == 0 && pv == 0) continue;
            out_visits[mv] += v;
            out_wins[mv] += tasks[t].out_wins[mv];
            saw_worker_mv[mv] = 1;
            if (pv == player_to_move) out_proven[mv] = player_to_move;
            if (pv != opp) all_lost_mv[mv] = 0;
        }
    }
    total_root_visits += total_iters;
    for (int mv = 0; mv < HEX_TOTAL; mv++) {
        if (saw_worker_mv[mv] && out_proven[mv] == 0 && all_lost_mv[mv]) {
            out_proven[mv] = opp;
        }
    }

    out_meta[0] = total_root_visits;
    out_meta[1] = total_iters;
    out_meta[2] = reused_visits;
    out_meta[3] = (int32_t)agg_root_proven;
    out_meta[4] = n_threads;
    out_meta[5] = vc_flags;
    out_meta[6] = dead_count;
    out_meta[7] = mustplay_size;
    return 0;
}
