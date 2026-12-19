/*
 * hex_mcts_core.c - High-throughput 11x11 Hex MCTS-RAVE-Solver engine (C11)
 *
 * Key design choices (exact Hex topology, zero heap churn during search):
 *  - Board: 11x11 flat array (0=EMPTY, 1=RED top-bottom, 2=BLUE left-right)
 *  - Coordinates: idx = r * 11 + q, 6 neighbors:
 *      (-1,0), (1,0), (0,-1), (0,1), (-1,1), (1,-1)
 *    4 corners belong to both adjacent edges.
 *  - Win check: 11-row uint16_t bitboard wave propagation (~30 ns/rollout).
 *  - Rollout: O(1) Fisher-Yates + Save-Bridge (stone + 2-row edge + optional
 *    3-row wing defense) + optional LGR1 (Last-Good-Reply with forgetting).
 *  - Tree: contiguous node arena (int32 indices, zero malloc in hot loop),
 *    Progressive Widening, tuned UCT-RAVE + Progressive Bias, exact 1-ring
 *    dead-cell pruning, MCTS-Solver proven win/loss propagation, and O(1)
 *    cross-move subtree reuse for pondering and multi-turn search.
 *  - Thread safety: no mutable global state; each HexMCTSEngine owns its pool
 *    and RNG (xoshiro256**).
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
#include <time.h>
#define HEX_API __attribute__((visibility("default")))
#endif

#define HEX_N 11
#define HEX_TOTAL 121
#define HEX_EMPTY 0
#define HEX_RED 1
#define HEX_BLUE 2
#define HEX_API_VERSION 1

#define MAX_STONE_SAVES 12
#define MAX_EDGE_SAVES 4
#define MAX_EDGE3_SAVES 8

#define DEFAULT_NODE_CAP 450000
#define DEFAULT_UNTRIED_CAP 12000000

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
    /* Fast Lemire multiply-high bounded random integer in [0, n) */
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

static int g_tables_ready = 0;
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
                /* (q, r) -> (q+1, r) same bit, (q+1, r-1) bit r-1 (w >> 1) */
                uint16_t rt = (uint16_t)((w | (w >> 1)) & b_col_mask[q + 1]);
                if (rt & (uint16_t)~reach[q + 1]) {
                    reach[q + 1] |= rt;
                    if (q + 1 == HEX_N - 1) return 1;
                    changed = 1;
                }
            }
            if (q > 0) {
                /* (q, r) -> (q-1, r) same bit, (q-1, r+1) bit r+1 (w << 1) */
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
    float wins;
    uint32_t amaf_visits;
    float amaf_wins;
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
    float rave_k;          /* if > 0, use sqrt(k / (3*v + k)) schedule */
    float prog_bias;       /* root progressive bias weight */
    float prior_visits;
    int32_t expand_threshold;
    int32_t pw_base;
    float pw_coeff;
    int32_t use_edge3_rollout;
    int32_t use_lgr;
    float lgr_prob;        /* probability to follow LGR1 reply when valid */
    int32_t use_dead_prune_tree;
    int32_t use_amaf_only_random;
    int32_t min_iterations;
    int32_t stop_on_root_proven;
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

    /* Per-engine LGR1 table: last good reply for (color, opp_last_move) */
    int16_t lgr1[3][HEX_TOTAL];

    Rng rng;
} HexMCTSEngine;

static inline int32_t alloc_node(HexMCTSEngine *e, uint8_t to_move, int16_t move_idx,
                                 int32_t parent, float prior_visits, float prior_wins,
                                 float prior_prob) {
    if (e->pool_used >= e->pool_cap) return -1;
    int32_t id = e->pool_used++;
    Node *n = &e->pool[id];
    n->visits = 0;
    n->wins = 0.0f;
    n->amaf_visits = 0;
    n->amaf_wins = 0.0f;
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

static inline int32_t find_child(const HexMCTSEngine *e, int32_t parent_id, int move_idx) {
    int32_t cid = e->pool[parent_id].first_child;
    while (cid >= 0) {
        if (e->pool[cid].move_idx == move_idx) return cid;
        cid = e->pool[cid].next_sibling;
    }
    return -1;
}

static void reset_lgr(HexMCTSEngine *e) {
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < HEX_TOTAL; i++) e->lgr1[c][i] = -1;
    }
}

HEX_API int hex_mcts_api_version(void) {
    return HEX_API_VERSION;
}

HEX_API HexMCTSEngine *hex_mcts_create(uint64_t seed) {
    init_tables();
    HexMCTSEngine *e = (HexMCTSEngine *)calloc(1, sizeof(HexMCTSEngine));
    if (!e) return NULL;
    e->pool_cap = DEFAULT_NODE_CAP;
    e->pool = (Node *)malloc((size_t)e->pool_cap * sizeof(Node));
    e->untried_cap = DEFAULT_UNTRIED_CAP;
    e->untried_pool = (uint8_t *)malloc((size_t)e->untried_cap);
    if (!e->pool || !e->untried_pool) {
        free(e->pool);
        free(e->untried_pool);
        free(e);
        return NULL;
    }
    e->pool_used = 0;
    e->untried_used = 0;
    e->root_idx = -1;
    e->cached_hist_len = -1;
    e->cached_player = 0;
    reset_lgr(e);
    rng_seed(&e->rng, seed);
    return e;
}

HEX_API void hex_mcts_destroy(HexMCTSEngine *e) {
    if (!e) return;
    free(e->pool);
    free(e->untried_pool);
    free(e);
}

HEX_API void hex_mcts_seed(HexMCTSEngine *e, uint64_t seed) {
    if (!e) return;
    rng_seed(&e->rng, seed);
}

HEX_API void hex_mcts_reset(HexMCTSEngine *e) {
    if (!e) return;
    e->pool_used = 0;
    e->untried_used = 0;
    e->root_idx = -1;
    e->cached_hist_len = -1;
    e->cached_player = 0;
    reset_lgr(e);
}

/* --------------------- Child Selection & Node Expansion ------------------ */

static int32_t select_rave_child(const HexMCTSEngine *e, int32_t node_id,
                                 const SearchParams *sp, int is_root) {
    const Node *node = &e->pool[node_id];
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
        const Node *ch = &e->pool[cid];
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
        float q_mc = (v > 0.0f) ? ((ch->wins + ch->prior_wins) / v) : 0.5f;
        float q = q_mc;
        if (ch->amaf_visits > 0) {
            float av = (float)ch->amaf_visits;
            float q_rave = ch->amaf_wins / av;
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

static void expand_internal_node(HexMCTSEngine *e, int32_t node_id,
                                 const uint8_t board[HEX_TOTAL],
                                 const uint8_t empties[HEX_TOTAL], int n_empty,
                                 int last_idx, const SearchParams *sp) {
    Node *node = &e->pool[node_id];
    if (e->untried_used + n_empty > e->untried_cap) {
        node->expanded = 1;
        node->untried_len = 0;
        node->untried_pos = 0;
        return;
    }

    int reply = (last_idx >= 0)
        ? save_bridge_reply(board, last_idx, node->to_move, sp->use_edge3_rollout)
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
        if (sp->use_dead_prune_tree && idx != reply && is_dead_cell_c(board, idx)) {
            continue;
        }
        float s = g_static_order[idx];
        if ((int)idx == reply) s += 100.0f;
        else if (is_hot[idx]) s += 10.0f;
        moves[mcnt] = idx;
        scores[mcnt] = s;
        mcnt++;
    }

    /* Fallback if all remaining empties were classified dead */
    if (mcnt == 0) {
        for (int i = 0; i < n_empty; i++) {
            uint8_t idx = empties[i];
            moves[mcnt] = idx;
            scores[mcnt] = g_static_order[idx];
            mcnt++;
        }
    }

    /* Insertion sort descending (highest priority at index 0) */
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

    node->untried_off = e->untried_used;
    node->untried_len = (uint8_t)mcnt;
    node->untried_pos = 0;
    memcpy(e->untried_pool + e->untried_used, moves, (size_t)mcnt);
    e->untried_used += mcnt;
    node->expanded = 1;
}

static int32_t widen_node(HexMCTSEngine *e, int32_t node_id) {
    Node *node = &e->pool[node_id];
    if (node->untried_pos >= node->untried_len) return -1;
    uint8_t next_idx = e->untried_pool[node->untried_off + node->untried_pos++];
    uint8_t next_player = (uint8_t)(node->to_move == HEX_RED ? HEX_BLUE : HEX_RED);
    int32_t cid = alloc_node(e, next_player, (int16_t)next_idx, node_id, 0.0f, 0.0f, 0.0f);
    if (cid < 0) return -1;
    node = &e->pool[node_id]; /* reload in case needed */
    e->pool[cid].next_sibling = node->first_child;
    node->first_child = cid;
    node->n_children++;
    return cid;
}

/* --------------------- Subtree Reuse & Root Seeding ---------------------- */

static int32_t try_reuse_subtree(HexMCTSEngine *e,
                                 const uint8_t *hist_moves,
                                 const uint8_t *hist_colors,
                                 int hist_len,
                                 uint8_t player) {
    if (e->root_idx < 0 || e->cached_hist_len < 0) return -1;
    if (e->pool_used > (e->pool_cap * 3) / 4 || e->untried_used > (e->untried_cap * 3) / 4) {
        return -1;
    }
    int delta = hist_len - e->cached_hist_len;
    if (delta < 0 || delta > 2) return -1;
    for (int i = 0; i < e->cached_hist_len; i++) {
        if (hist_moves[i] != e->cached_hist_moves[i] || hist_colors[i] != e->cached_hist_colors[i]) {
            return -1;
        }
    }
    int32_t cur = e->root_idx;
    if (delta == 0) {
        if (e->cached_player != player) return -1;
    } else {
        for (int i = e->cached_hist_len; i < hist_len; i++) {
            if (e->pool[cur].to_move != hist_colors[i]) return -1;
            cur = find_child(e, cur, (int)hist_moves[i]);
            if (cur < 0) return -1;
        }
        if (e->pool[cur].to_move != player) return -1;
    }
    e->pool[cur].parent = -1;
    return cur;
}

static void seed_root(HexMCTSEngine *e, int32_t root_id,
                      const uint8_t board[HEX_TOTAL],
                      const int32_t *cand_moves,
                      const float *cand_priors,
                      const float *cand_probs,
                      int n_cands,
                      int restrict_to_cands,
                      float prior_visits) {
    uint8_t next_player = (uint8_t)(e->pool[root_id].to_move == HEX_RED ? HEX_BLUE : HEX_RED);
    uint8_t allowed[HEX_TOTAL];
    memset(allowed, 0, sizeof(allowed));

    for (int i = 0; i < n_cands; i++) {
        int mv = cand_moves[i];
        if (mv < 0 || mv >= HEX_TOTAL || board[mv] != HEX_EMPTY) continue;
        allowed[mv] = 1;
        float pv = prior_visits;
        float pprob = cand_priors[i];
        float raw_prob = cand_probs ? cand_probs[i] : pprob;
        int32_t cid = find_child(e, root_id, mv);
        if (cid < 0) {
            cid = alloc_node(e, next_player, (int16_t)mv, root_id, pv, pv * pprob, raw_prob);
            if (cid < 0) break;
            e->pool[cid].next_sibling = e->pool[root_id].first_child;
            e->pool[root_id].first_child = cid;
            e->pool[root_id].n_children++;
        } else {
            e->pool[cid].parent = root_id;
            e->pool[cid].prior_visits = pv;
            e->pool[cid].prior_wins = pv * pprob;
            e->pool[cid].prior_prob = raw_prob;
        }
    }

    if (restrict_to_cands && n_cands > 0) {
        int32_t prev = -1;
        int32_t cid = e->pool[root_id].first_child;
        uint8_t count = 0;
        while (cid >= 0) {
            int32_t nxt = e->pool[cid].next_sibling;
            if (!allowed[e->pool[cid].move_idx]) {
                if (prev < 0) e->pool[root_id].first_child = nxt;
                else e->pool[prev].next_sibling = nxt;
            } else {
                prev = cid;
                count++;
            }
            cid = nxt;
        }
        e->pool[root_id].n_children = count;
    }

    e->pool[root_id].untried_len = 0;
    e->pool[root_id].untried_pos = 0;
    e->pool[root_id].expanded = 1;
}

/* ----------------------------- Main Search API --------------------------- */

/*
 * Outputs written to out_visits[121], out_wins[121], out_proven[121],
 * and stats: out_meta[0]=total_root_visits, out_meta[1]=new_iters,
 *            out_meta[2]=reused_visits, out_meta[3]=root_proven_winner.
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

    double started = hex_now_sec();
    double deadline = started + ((time_limit_sec > 0.001) ? time_limit_sec : 0.001);

    /* Base board state */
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

    /* Try subtree reuse */
    int32_t root_id = -1;
    int32_t reused_visits = 0;
    if (hist_moves && hist_colors && hist_len >= 0 && hist_len <= HEX_TOTAL) {
        root_id = try_reuse_subtree(e, hist_moves, hist_colors, hist_len, player_to_move);
    }
    if (root_id < 0) {
        e->pool_used = 0;
        e->untried_used = 0;
        root_id = alloc_node(e, player_to_move, -1, -1, 0.0f, 0.0f, 0.0f);
        if (hist_len == 0) reset_lgr(e);
    } else {
        reused_visits = (int32_t)e->pool[root_id].visits;
    }
    e->root_idx = root_id;

    seed_root(e, root_id, base_board, cand_moves, cand_priors, cand_probs,
              n_cands, restrict_to_cands, sp->prior_visits);

    if (base_n_empty == 0 || e->pool[root_id].first_child < 0) {
        memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
        memset(out_wins, 0, HEX_TOTAL * sizeof(float));
        memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));
        out_meta[0] = (int32_t)e->pool[root_id].visits;
        out_meta[1] = 0;
        out_meta[2] = reused_visits;
        out_meta[3] = (int32_t)e->pool[root_id].proven_winner;
        return 0;
    }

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

    uint8_t board[HEX_TOTAL];
    uint8_t empties[HEX_TOTAL];
    int8_t pos[HEX_TOTAL];
    uint16_t red_row[HEX_N];
    uint16_t blue_col[HEX_N];
    int16_t rollout_opp[HEX_TOTAL];
    int16_t rollout_rep[HEX_TOTAL];
    uint8_t rollout_clr[HEX_TOTAL];

    while (1) {
        if (iterations >= min_iters) {
            if ((iterations & 63) == 0) {
                if (hex_now_sec() >= deadline) break;
                if (cancel_flag && *cancel_flag) break;
            }
        }
        if (stop_proven && e->pool[root_id].proven_winner == player_to_move) break;
        if (e->pool_used >= e->pool_cap - 4) break;

        memcpy(board, base_board, HEX_TOTAL);
        memcpy(empties, base_empties, HEX_TOTAL);
        memcpy(pos, base_pos, HEX_TOTAL);
        memcpy(red_row, base_red_row, sizeof(red_row));
        memcpy(blue_col, base_blue_col, sizeof(blue_col));

        int n_empty = base_n_empty;
        int red_cnt = base_red_cnt;
        int blue_cnt = base_blue_cnt;
        int last_idx = base_last_idx;

        uint64_t red_lo = 0, red_hi = 0;
        uint64_t blue_lo = 0, blue_hi = 0;

        /* 1. Selection & Progressive Widening */
        int32_t node_id = root_id;
        while (e->pool[node_id].proven_winner == 0 && n_empty > 0) {
            Node *cur = &e->pool[node_id];
            if (!cur->expanded) {
                if ((int)cur->visits >= expand_thr) {
                    expand_internal_node(e, node_id, board, empties, n_empty, last_idx, sp);
                    cur = &e->pool[node_id];
                } else {
                    break;
                }
            }

            int32_t cid = -1;
            if (cur->untried_pos < cur->untried_len) {
                int max_ch = pw_base + (int)(pw_coeff * sqrtf((float)(cur->visits + 1u)));
                if ((int)cur->n_children < max_ch) {
                    cid = widen_node(e, node_id);
                } else {
                    cid = select_rave_child(e, node_id, sp, node_id == root_id);
                }
            } else if (cur->first_child >= 0) {
                cid = select_rave_child(e, node_id, sp, node_id == root_id);
            } else {
                break;
            }
            if (cid < 0) break;

            uint8_t mover = e->pool[node_id].to_move;
            int idx = (int)e->pool[cid].move_idx;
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

            if (e->pool[node_id].proven_winner == 0) {
                if (mover == HEX_RED && red_cnt >= HEX_N && red_won_bitboard(red_row)) {
                    e->pool[node_id].proven_winner = HEX_RED;
                    break;
                }
                if (mover == HEX_BLUE && blue_cnt >= HEX_N && blue_won_bitboard(blue_col)) {
                    e->pool[node_id].proven_winner = HEX_BLUE;
                    break;
                }
            }
            if (e->pool[node_id].visits == 0) break;
        }

        /* 2. Rollout (Save-Bridge + optional LGR1) */
        uint8_t winner;
        if (e->pool[node_id].proven_winner != 0) {
            winner = e->pool[node_id].proven_winner;
        } else {
            uint8_t current = e->pool[node_id].to_move;
            int n_lgr = 0;
            while (n_empty > 0) {
                int idx = -1;
                int forced = 0;
                if (last_idx >= 0) {
                    idx = save_bridge_reply(board, last_idx, current, use_edge3);
                    if (idx >= 0) {
                        forced = 1;
                    } else if (use_lgr && lgr_prob > 0.0f) {
                        int rep = e->lgr1[current][last_idx];
                        if (rep >= 0 && board[rep] == HEX_EMPTY && rng_unit(&e->rng) < lgr_prob) {
                            idx = rep;
                        }
                    }
                }
                if (idx < 0) {
                    int k = rng_randrange(&e->rng, n_empty);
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
            /* Full board: no draws in Hex, so RED wins iff RED connects top-bottom */
            winner = red_won_bitboard(red_row) ? HEX_RED : HEX_BLUE;

            if (use_lgr) {
                for (int i = 0; i < n_lgr; i++) {
                    uint8_t c = rollout_clr[i];
                    int16_t om = rollout_opp[i];
                    if (c == winner) {
                        e->lgr1[c][om] = rollout_rep[i];
                    } else if (e->lgr1[c][om] == rollout_rep[i]) {
                        e->lgr1[c][om] = -1; /* forget on loss */
                    }
                }
            }
        }

        /* 3. Backpropagation (MC + AMAF/RAVE + MCTS-Solver) */
        int32_t cur_id = node_id;
        while (cur_id >= 0) {
            Node *cur = &e->pool[cur_id];
            cur->visits++;
            int32_t pid = cur->parent;
            if (pid >= 0 && winner == e->pool[pid].to_move) {
                cur->wins += 1.0f;
            }

            if (cur->proven_winner == 0 && cur->expanded && cur->first_child >= 0) {
                uint8_t to_m = cur->to_move;
                uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);
                int any_win = 0;
                int all_loss = (cur->untried_pos >= cur->untried_len);
                int32_t ch = cur->first_child;
                while (ch >= 0) {
                    uint8_t pw = e->pool[ch].proven_winner;
                    if (pw == to_m) {
                        any_win = 1;
                        break;
                    }
                    if (pw != opp) all_loss = 0;
                    ch = e->pool[ch].next_sibling;
                }
                if (any_win) cur->proven_winner = to_m;
                else if (all_loss) cur->proven_winner = opp;
            }

            if (cur->expanded && cur->first_child >= 0) {
                uint64_t m_lo = (cur->to_move == HEX_RED) ? red_lo : blue_lo;
                uint64_t m_hi = (cur->to_move == HEX_RED) ? red_hi : blue_hi;
                float won = (winner == cur->to_move) ? 1.0f : 0.0f;
                int32_t ch = cur->first_child;
                while (ch >= 0) {
                    int m_idx = (int)e->pool[ch].move_idx;
                    int hit = (m_idx < 64) ? (int)((m_lo >> m_idx) & 1ULL)
                                           : (int)((m_hi >> (m_idx - 64)) & 1ULL);
                    if (hit) {
                        e->pool[ch].amaf_visits++;
                        e->pool[ch].amaf_wins += won;
                    }
                    ch = e->pool[ch].next_sibling;
                }
            }
            cur_id = pid;
        }
        iterations++;
    }

    /* Persist history for next-turn subtree reuse */
    if (hist_moves && hist_colors && hist_len >= 0 && hist_len <= HEX_TOTAL) {
        if (hist_len > 0) {
            memcpy(e->cached_hist_moves, hist_moves, (size_t)hist_len);
            memcpy(e->cached_hist_colors, hist_colors, (size_t)hist_len);
        }
        e->cached_hist_len = hist_len;
        e->cached_player = player_to_move;
    }

    /* Export root children stats */
    memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
    memset(out_wins, 0, HEX_TOTAL * sizeof(float));
    memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));
    int32_t ch = e->pool[root_id].first_child;
    while (ch >= 0) {
        int mv = (int)e->pool[ch].move_idx;
        if (mv >= 0 && mv < HEX_TOTAL) {
            out_visits[mv] = e->pool[ch].visits;
            out_wins[mv] = e->pool[ch].wins;
            out_proven[mv] = e->pool[ch].proven_winner;
        }
        ch = e->pool[ch].next_sibling;
    }

    out_meta[0] = (int32_t)e->pool[root_id].visits;
    out_meta[1] = iterations;
    out_meta[2] = reused_visits;
    out_meta[3] = (int32_t)e->pool[root_id].proven_winner;
    return 0;
}
