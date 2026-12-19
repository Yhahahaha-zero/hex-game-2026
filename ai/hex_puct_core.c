/*
 * hex_puct_core.c - World-Class Batched GPU-Leaf DAG-PUCT + H-Search Core (C11)
 *
 * Designed for KataHex + Benzene hybrid search on RTX 5060 (BF16) + Ultra 9:
 *  - Zobrist Transposition Table (DAG): identical positions reached via
 *    different move orders share neural evaluations and MCTS-Solver proofs.
 *  - KataGo PUCT formula with dynamic cpuct + FPU reduction + optional root
 *    Dirichlet noise (for self-play RL).
 *  - Zero-copy batched leaf collector: 1 C call collects B=16..64 unexpanded
 *    leaves with Virtual Loss, encodes all B canonical boards in C11 (<3us/board),
 *    and applies batched GPU (policy_logits, value) + MCTS-Solver backprop.
 *  - Integrates exact 121-bit H-Search VC/SC & Mustplay pruning at both root
 *    and high-visit internal nodes (visits == 256), plus dead-cell pruning.
 *  - Also exports hex_encode_batch_c() for 50x faster RL dataset encoding.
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
#define PUCT_API_VERSION 1

#define PUCT_MAX_NODES 700000
#define PUCT_MAX_EDGES 24000000
#define PUCT_TT_BITS 20
#define PUCT_TT_SIZE (1u << PUCT_TT_BITS)
#define PUCT_TT_MASK (PUCT_TT_SIZE - 1u)
#define PUCT_MAX_BATCH 128
#define PUCT_MAX_COLLISIONS 256
#define PUCT_NUM_SLOTS 2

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

typedef struct { uint64_t s[4]; } Rng;

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed ? seed : 0x20261219fedcba98ULL;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rng_next(Rng *r) {
    const uint64_t res = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static inline double rng_uniform(Rng *r) {
    return ((double)(rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

/* Marsaglia-Tsang gamma sampler for exact root Dirichlet noise */
static double rng_gamma(Rng *r, double alpha) {
    if (alpha < 1.0) {
        double u = rng_uniform(r);
        return rng_gamma(r, alpha + 1.0) * pow(u, 1.0 / alpha);
    }
    double d = alpha - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double u1 = rng_uniform(r), u2 = rng_uniform(r);
        double z = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
        double v = 1.0 + c * z;
        if (v <= 0.0) continue;
        v = v * v * v;
        double u = rng_uniform(r);
        if (u < 1.0 - 0.0331 * z * z * z * z) return d * v;
        if (log(u) < 0.5 * z * z + d * (1.0 - v + log(v))) return d * v;
    }
}

/* -------------------------- Static Read-Only Tables ---------------------- */

static volatile int32_t g_puct_tables_ready = 0;
static uint8_t g_nb[HEX_TOTAL][6];
static uint8_t g_nb_cnt[HEX_TOTAL];
static uint8_t g_ring[HEX_TOTAL][6];
static uint8_t g_is_corner[HEX_TOTAL];
static uint64_t g_zobrist[3][HEX_TOTAL];
static uint64_t g_zobrist_side[3];

static void init_puct_tables(void) {
    if (g_puct_tables_ready) return;
    static const int dq_ring[6] = {0, 1, 1, 0, -1, -1};
    static const int dr_ring[6] = {-1, -1, 0, 1, 1, 0};

    for (int r = 0; r < HEX_N; r++) {
        for (int q = 0; q < HEX_N; q++) {
            int idx = r * HEX_N + q;
            int cnt = 0;
            g_is_corner[idx] = (uint8_t)((q == 0 || q == HEX_N - 1) && (r == 0 || r == HEX_N - 1));
            for (int d = 0; d < 6; d++) {
                int nq = q + dq_ring[d], nr = r + dr_ring[d];
                if (nq >= 0 && nq < HEX_N && nr >= 0 && nr < HEX_N) {
                    uint8_t nidx = (uint8_t)(nr * HEX_N + nq);
                    g_nb[idx][cnt++] = nidx;
                    g_ring[idx][d] = nidx;
                } else if (nr < 0 || nr >= HEX_N) {
                    g_ring[idx][d] = 255;
                } else {
                    g_ring[idx][d] = 254;
                }
            }
            g_nb_cnt[idx] = (uint8_t)cnt;
        }
    }

    uint64_t zseed = 0x20261111deadbeefULL;
    for (int c = 0; c < 3; c++) {
        g_zobrist_side[c] = splitmix64(&zseed);
        for (int i = 0; i < HEX_TOTAL; i++) {
            g_zobrist[c][i] = splitmix64(&zseed);
        }
    }
    g_puct_tables_ready = 1;
}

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
            uint16_t s = r_mask[r], prev;
            do { prev = w; w |= (uint16_t)(((w << 1) | (w >> 1)) & s); } while (w != prev);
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
                if (up & (uint16_t)~reach[r - 1]) { reach[r - 1] |= up; changed = 1; }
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
            uint16_t s = b_col_mask[q], prev;
            do { prev = w; w |= (uint16_t)(((w << 1) | (w >> 1)) & s); } while (w != prev);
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
                if (lf & (uint16_t)~reach[q - 1]) { reach[q - 1] |= lf; changed = 1; }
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
        if (a == c && a == d) return 1;
        if (a == c && e != HEX_EMPTY && e != a) return 1;
        if (d != HEX_EMPTY && d == e && d != a) return 1;
    }
    return 0;
}

#define HEX_PUCT_HAS_NB_TABLES 1
#include "hex_encode_c.h"
#include "hex_vc.h"

/* ------------------------- DAG-PUCT Data Structures ---------------------- */

#define NODE_UNEXPANDED 0
#define NODE_PENDING 1
#define NODE_EXPANDED 2

typedef struct {
    int32_t child_id;
    uint32_t visits;
    float wins;         /* in [0, visits] from parent's to_move view */
    float prior;        /* softmax policy prob */
    uint16_t vloss;
    uint8_t move_idx;
    uint8_t proven_winner;
} PuctEdge;

typedef struct {
    uint64_t hash;
    uint32_t visits;
    float value_sum;    /* sum of win-probs in [0, 1] from this node's to_move view */
    float nn_value;     /* raw NN eval in [0, 1] from this node's to_move view */
    int32_t edge_off;
    uint16_t vloss;
    uint8_t n_edges;
    uint8_t to_move;
    uint8_t state;
    uint8_t proven_winner;
    uint8_t vc_checked;
    uint8_t has_noise;
} PuctNode;

typedef struct {
    float cpuct_init;
    float cpuct_base;
    float fpu_reduction;
    float root_fpu_reduction;
    float policy_temp;
    float dirichlet_alpha;
    float dirichlet_eps;
    float vloss_weight;       /* virtual loss penalty weight (default 1.0) */
    int32_t use_dead_prune;
    int32_t use_hsearch_root;
    int32_t use_hsearch_internal;
    int32_t internal_vc_visits; /* trigger lightweight H-Search once at this visit count */
    float root_vc_ms;
    float internal_vc_ms;
    int32_t n_planes;         /* 12 for HexNetV6, 16 for HexNetV7 */
} PuctParams;

typedef struct {
    int32_t node_id;
    int32_t path_len;
    int32_t path_nodes[HEX_TOTAL + 2];
    int32_t path_edges[HEX_TOTAL + 2];
    uint8_t board[HEX_TOTAL];
    uint8_t to_move;
    uint8_t use_mustplay;
    Bit121 mustplay;
} PendingLeaf;

typedef struct {
    int32_t path_len;
    int32_t path_nodes[HEX_TOTAL + 2];
    int32_t path_edges[HEX_TOTAL + 2];
} CollisionPath;

typedef struct {
    PuctNode *nodes;
    int32_t node_cap;
    int32_t node_used;

    PuctEdge *edges;
    int32_t edge_cap;
    int32_t edge_used;

    int32_t *tt; /* PUCT_TT_SIZE open-addressing slots, -1 = empty */
    int32_t tt_hits;

    VCWorkspace *vc_ws;
    Rng rng;

    /* Active search state */
    uint8_t base_board[HEX_TOTAL];
    uint16_t base_red_row[HEX_N];
    uint16_t base_blue_col[HEX_N];
    int base_red_cnt;
    int base_blue_cnt;
    int base_last_idx;
    uint8_t root_player;
    int32_t root_id;
    int32_t reused_visits;
    int32_t new_evals;
    int32_t terminal_hits;
    int32_t vc_flags;
    int32_t dead_count;
    int32_t mustplay_size;
    int32_t instant_win_move;
    Bit121 root_mustplay;
    int root_has_mustplay;
    uint8_t root_prune_mask[HEX_TOTAL];
    PuctParams params;

    /* Dual-slot pending GPU batches (supports double-buffered async CPU/GPU pipeline) */
    PendingLeaf pending[PUCT_NUM_SLOTS][PUCT_MAX_BATCH];
    int32_t pending_cnt[PUCT_NUM_SLOTS];
    CollisionPath collisions[PUCT_NUM_SLOTS][PUCT_MAX_COLLISIONS];
    int32_t collision_cnt[PUCT_NUM_SLOTS];
} HexPuctEngine;

/* ----------------------------- Hash & TT Helpers ------------------------- */

static uint64_t compute_board_hash(const uint8_t board[HEX_TOTAL], uint8_t to_move) {
    uint64_t h = g_zobrist_side[to_move];
    for (int i = 0; i < HEX_TOTAL; i++) {
        uint8_t v = board[i];
        if (v) h ^= g_zobrist[v][i];
    }
    return h;
}

static int32_t tt_find(const HexPuctEngine *e, uint64_t hash, uint8_t to_move) {
    uint32_t slot = (uint32_t)hash & PUCT_TT_MASK;
    for (int probe = 0; probe < 16; probe++) {
        int32_t id = e->tt[(slot + (uint32_t)probe) & PUCT_TT_MASK];
        if (id < 0) return -1;
        if (e->nodes[id].hash == hash && e->nodes[id].to_move == to_move) return id;
    }
    return -1;
}

static void tt_insert(HexPuctEngine *e, uint64_t hash, int32_t node_id) {
    uint32_t slot = (uint32_t)hash & PUCT_TT_MASK;
    for (int probe = 0; probe < 16; probe++) {
        uint32_t idx = (slot + (uint32_t)probe) & PUCT_TT_MASK;
        if (e->tt[idx] < 0) {
            e->tt[idx] = node_id;
            return;
        }
    }
    /* Replace head slot on full probe window (safe: node still lives in arena) */
    e->tt[slot] = node_id;
}

static int32_t alloc_puct_node(HexPuctEngine *e, uint64_t hash, uint8_t to_move) {
    if (e->node_used >= e->node_cap) return -1;
    int32_t id = e->node_used++;
    PuctNode *n = &e->nodes[id];
    n->hash = hash;
    n->visits = 0;
    n->value_sum = 0.0f;
    n->nn_value = 0.5f;
    n->edge_off = -1;
    n->vloss = 0;
    n->n_edges = 0;
    n->to_move = to_move;
    n->state = NODE_UNEXPANDED;
    n->proven_winner = 0;
    n->vc_checked = 0;
    n->has_noise = 0;
    tt_insert(e, hash, id);
    return id;
}

/* ----------------------------- Lifecycle API ----------------------------- */

HEX_API int hex_puct_api_version(void) { return PUCT_API_VERSION; }

HEX_API HexPuctEngine *hex_puct_create(uint64_t seed, int32_t max_nodes, int32_t max_edges) {
    init_puct_tables();
    HexPuctEngine *e = (HexPuctEngine *)calloc(1, sizeof(HexPuctEngine));
    if (!e) return NULL;
    e->node_cap = (max_nodes > 1000) ? max_nodes : PUCT_MAX_NODES;
    e->edge_cap = (max_edges > 10000) ? max_edges : PUCT_MAX_EDGES;
    e->nodes = (PuctNode *)malloc((size_t)e->node_cap * sizeof(PuctNode));
    e->edges = (PuctEdge *)malloc((size_t)e->edge_cap * sizeof(PuctEdge));
    e->tt = (int32_t *)malloc((size_t)PUCT_TT_SIZE * sizeof(int32_t));
    e->vc_ws = (VCWorkspace *)calloc(1, sizeof(VCWorkspace));
    if (!e->nodes || !e->edges || !e->tt || !e->vc_ws) {
        free(e->nodes); free(e->edges); free(e->tt); free(e->vc_ws); free(e);
        return NULL;
    }
    memset(e->tt, -1, (size_t)PUCT_TT_SIZE * sizeof(int32_t));
    e->root_id = -1;
    e->instant_win_move = -1;
    rng_seed(&e->rng, seed);
    return e;
}

HEX_API void hex_puct_destroy(HexPuctEngine *e) {
    if (!e) return;
    free(e->nodes);
    free(e->edges);
    free(e->tt);
    free(e->vc_ws);
    free(e);
}

HEX_API void hex_puct_reset(HexPuctEngine *e) {
    if (!e) return;
    e->node_used = 0;
    e->edge_used = 0;
    e->tt_hits = 0;
    e->root_id = -1;
    for (int s = 0; s < PUCT_NUM_SLOTS; s++) {
        e->pending_cnt[s] = 0;
        e->collision_cnt[s] = 0;
    }
    memset(e->tt, -1, (size_t)PUCT_TT_SIZE * sizeof(int32_t));
}

/* ----------------------------- Fast Encoder Export ----------------------- */

HEX_API void hex_encode_batch_c(const uint8_t *boards_flat,
                                const uint8_t *players,
                                const int32_t *last_idxs,
                                int32_t count,
                                int32_t n_planes,
                                float *out_planes) {
    if (!boards_flat || !players || !out_planes || count <= 0) return;
    init_puct_tables();
    int planes = (n_planes >= 16) ? 16 : 12;
    for (int i = 0; i < count; i++) {
        int li = last_idxs ? (int)last_idxs[i] : -1;
        hex_encode_canonical_c(boards_flat + i * HEX_TOTAL, players[i], li, planes,
                               out_planes + (size_t)i * (size_t)planes * HEX_TOTAL);
    }
}

/* ----------------------------- Solver & Backprop ------------------------- */

static void apply_root_dirichlet(HexPuctEngine *e, PuctNode *root) {
    if (root->has_noise || root->n_edges <= 1) return;
    float alpha = e->params.dirichlet_alpha;
    float eps = e->params.dirichlet_eps;
    if (alpha <= 0.0f || eps <= 0.0f) return;

    double noise[HEX_TOTAL];
    double sum = 0.0;
    for (int i = 0; i < (int)root->n_edges; i++) {
        noise[i] = rng_gamma(&e->rng, (double)alpha);
        sum += noise[i];
    }
    if (sum <= 1e-12) return;
    PuctEdge *ed = &e->edges[root->edge_off];
    for (int i = 0; i < (int)root->n_edges; i++) {
        ed[i].prior = (1.0f - eps) * ed[i].prior + eps * (float)(noise[i] / sum);
    }
    root->has_noise = 1;
}

static void update_solver_upward(HexPuctEngine *e, int32_t node_id) {
    PuctNode *n = &e->nodes[node_id];
    if (n->proven_winner != 0 || n->state != NODE_EXPANDED || n->n_edges == 0) return;
    uint8_t to_m = n->to_move;
    uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);
    PuctEdge *ed = &e->edges[n->edge_off];
    int all_loss = 1;
    for (int i = 0; i < (int)n->n_edges; i++) {
        uint8_t pw = ed[i].proven_winner;
        if (pw == 0 && ed[i].child_id >= 0) {
            pw = e->nodes[ed[i].child_id].proven_winner;
            ed[i].proven_winner = pw;
        }
        if (pw == to_m) {
            n->proven_winner = to_m;
            return;
        }
        if (pw != opp) all_loss = 0;
    }
    if (all_loss) n->proven_winner = opp;
}

static void backprop_value(HexPuctEngine *e,
                           const int32_t *path_nodes,
                           const int32_t *path_edges,
                           int path_len,
                           float leaf_val_for_leaf_mover,
                           int remove_vloss) {
    /* leaf_val_for_leaf_mover is win probability in [0, 1] for path_nodes[path_len-1]->to_move */
    float val = leaf_val_for_leaf_mover;
    for (int d = path_len - 1; d >= 0; d--) {
        int32_t nid = path_nodes[d];
        PuctNode *n = &e->nodes[nid];
        if (remove_vloss && n->vloss > 0) n->vloss--;
        n->visits++;
        n->value_sum += val;
        if (d < path_len - 1) {
            int32_t eid = path_edges[d];
            PuctEdge *ed = &e->edges[eid];
            if (remove_vloss && ed->vloss > 0) ed->vloss--;
            ed->visits++;
            /* ed->wins is from parent's to_move view, which equals val at depth d */
            ed->wins += val;
            if (ed->child_id >= 0 && e->nodes[ed->child_id].proven_winner != 0) {
                ed->proven_winner = e->nodes[ed->child_id].proven_winner;
            }
            update_solver_upward(e, nid);
        }
        val = 1.0f - val;
    }
}

static void revert_vloss(HexPuctEngine *e, const int32_t *path_nodes,
                         const int32_t *path_edges, int path_len) {
    for (int d = 0; d < path_len; d++) {
        if (e->nodes[path_nodes[d]].vloss > 0) e->nodes[path_nodes[d]].vloss--;
        if (d < path_len - 1) {
            if (e->edges[path_edges[d]].vloss > 0) e->edges[path_edges[d]].vloss--;
        }
    }
}

static void abort_pending_slot(HexPuctEngine *e, int slot) {
    if (slot < 0 || slot >= PUCT_NUM_SLOTS) return;
    for (int i = 0; i < e->pending_cnt[slot]; i++) {
        PendingLeaf *pl = &e->pending[slot][i];
        if (pl->node_id >= 0 && pl->node_id < e->node_used &&
            e->nodes[pl->node_id].state == NODE_PENDING) {
            e->nodes[pl->node_id].state = NODE_UNEXPANDED;
        }
        revert_vloss(e, pl->path_nodes, pl->path_edges, pl->path_len);
    }
    for (int i = 0; i < e->collision_cnt[slot]; i++) {
        CollisionPath *cp = &e->collisions[slot][i];
        revert_vloss(e, cp->path_nodes, cp->path_edges, cp->path_len);
    }
    e->pending_cnt[slot] = 0;
    e->collision_cnt[slot] = 0;
}

static void abort_pending_batch(HexPuctEngine *e) {
    for (int s = 0; s < PUCT_NUM_SLOTS; s++) {
        if (e->pending_cnt[s] > 0 || e->collision_cnt[s] > 0) {
            abort_pending_slot(e, s);
        }
    }
}

HEX_API void hex_puct_abort_pending(HexPuctEngine *e) {
    if (!e) return;
    abort_pending_batch(e);
}

/*
 * Reachable-Subtree Compaction (DAG GC):
 * Keeps 100% of nodes/edges reachable from `old_root_id`, reclaims dead sibling
 * branches from long pondering, and rebuilds the Zobrist TT cleanly.
 * Returns the new root_id (0 on success, or old_root_id unchanged on OOM).
 */
static int32_t compact_dag_to_root(HexPuctEngine *e, int32_t old_root_id) {
    if (old_root_id < 0 || old_root_id >= e->node_used) return -1;
    int32_t old_n = e->node_used;
    int32_t *remap = (int32_t *)malloc((size_t)old_n * sizeof(int32_t));
    int32_t *queue = (int32_t *)malloc((size_t)old_n * sizeof(int32_t));
    if (!remap || !queue) {
        free(remap);
        free(queue);
        return old_root_id;
    }
    for (int32_t i = 0; i < old_n; i++) remap[i] = -1;

    int32_t qh = 0, qt = 0;
    remap[old_root_id] = 0;
    queue[qt++] = old_root_id;
    int64_t need_edges = 0;

    while (qh < qt) {
        int32_t uid = queue[qh++];
        const PuctNode *un = &e->nodes[uid];
        if (un->state == NODE_EXPANDED && un->n_edges > 0 && un->edge_off >= 0) {
            need_edges += (int64_t)un->n_edges;
            const PuctEdge *ed = &e->edges[un->edge_off];
            for (int i = 0; i < (int)un->n_edges; i++) {
                int32_t cid = ed[i].child_id;
                if (cid >= 0 && cid < old_n && remap[cid] < 0) {
                    remap[cid] = qt;
                    queue[qt++] = cid;
                }
            }
        }
    }

    int32_t new_n = qt;
    if (new_n >= (e->node_cap * 4) / 5 || need_edges >= ((int64_t)e->edge_cap * 4) / 5) {
        /* Even reachable subtree is almost full: fallback cleanly to full reset */
        free(remap);
        free(queue);
        hex_puct_reset(e);
        return -1;
    }

    PuctNode *new_nodes = (PuctNode *)malloc((size_t)e->node_cap * sizeof(PuctNode));
    PuctEdge *new_edges = (PuctEdge *)malloc((size_t)e->edge_cap * sizeof(PuctEdge));
    if (!new_nodes || !new_edges) {
        free(new_nodes);
        free(new_edges);
        free(remap);
        free(queue);
        return old_root_id;
    }

    int32_t edge_cursor = 0;
    for (int32_t idx = 0; idx < new_n; idx++) {
        int32_t old_id = queue[idx];
        PuctNode copy = e->nodes[old_id];
        copy.vloss = 0;
        if (copy.state == NODE_PENDING) copy.state = NODE_UNEXPANDED;
        if (copy.state == NODE_EXPANDED && copy.n_edges > 0 && copy.edge_off >= 0) {
            const PuctEdge *src = &e->edges[copy.edge_off];
            PuctEdge *dst = &new_edges[edge_cursor];
            for (int i = 0; i < (int)copy.n_edges; i++) {
                dst[i] = src[i];
                dst[i].vloss = 0;
                if (dst[i].child_id >= 0 && dst[i].child_id < old_n) {
                    dst[i].child_id = remap[dst[i].child_id];
                } else {
                    dst[i].child_id = -1;
                }
            }
            copy.edge_off = edge_cursor;
            edge_cursor += (int32_t)copy.n_edges;
        } else {
            copy.edge_off = -1;
            copy.n_edges = 0;
        }
        new_nodes[idx] = copy;
    }

    free(e->nodes);
    free(e->edges);
    e->nodes = new_nodes;
    e->edges = new_edges;
    e->node_used = new_n;
    e->edge_used = edge_cursor;
    memset(e->tt, -1, (size_t)PUCT_TT_SIZE * sizeof(int32_t));
    for (int32_t idx = 0; idx < new_n; idx++) {
        tt_insert(e, e->nodes[idx].hash, idx);
    }

    free(remap);
    free(queue);
    return 0;
}

/* ----------------------------- Search Begin API -------------------------- */

/*
 * Returns:
 *   0 = ready for collect/apply GPU batches
 *   1 = instant proven 1-move win found (see out_meta / instant_win_move)
 *  -1 = error
 */
HEX_API int hex_puct_begin_search(
    HexPuctEngine *e,
    const uint8_t *board_in,
    uint8_t player_to_move,
    int32_t last_idx,
    const PuctParams *params
) {
    if (!e || !board_in || !params) return -1;
    init_puct_tables();
    abort_pending_batch(e);
    e->params = *params;
    e->root_player = player_to_move;
    e->base_last_idx = last_idx;
    for (int s = 0; s < PUCT_NUM_SLOTS; s++) {
        e->pending_cnt[s] = 0;
        e->collision_cnt[s] = 0;
    }
    e->new_evals = 0;
    e->terminal_hits = 0;
    e->vc_flags = 0;
    e->dead_count = 0;
    e->mustplay_size = 0;
    e->instant_win_move = -1;
    e->root_has_mustplay = 0;
    e->root_mustplay = b121_zero();
    memset(e->root_prune_mask, 0, sizeof(e->root_prune_mask));

    memset(e->base_red_row, 0, sizeof(e->base_red_row));
    memset(e->base_blue_col, 0, sizeof(e->base_blue_col));
    e->base_red_cnt = 0;
    e->base_blue_cnt = 0;
    int n_empty = 0;
    for (int i = 0; i < HEX_TOTAL; i++) {
        uint8_t v = board_in[i];
        e->base_board[i] = v;
        if (v == HEX_EMPTY) {
            n_empty++;
        } else {
            int r = i / HEX_N, q = i % HEX_N;
            if (v == HEX_RED) {
                e->base_red_cnt++;
                e->base_red_row[r] |= (uint16_t)(1u << q);
            } else {
                e->base_blue_cnt++;
                e->base_blue_col[q] |= (uint16_t)(1u << r);
            }
        }
    }

    /* Root dead cells & H-Search VC/SC proof / Mustplay restriction */
    uint8_t dead_mask[HEX_TOTAL], cap_for[3][HEX_TOTAL];
    int8_t cap_partner[3][HEX_TOTAL];
    memset(dead_mask, 0, sizeof(dead_mask));
    int n_stones = e->base_red_cnt + e->base_blue_cnt;
    if (params->use_dead_prune || params->use_hsearch_root) {
        hex_analyze_inferior(e->base_board, dead_mask, cap_for, cap_partner);
        uint8_t opp_c = (uint8_t)(player_to_move == HEX_RED ? HEX_BLUE : HEX_RED);
        for (int i = 0; i < HEX_TOTAL; i++) {
            if (dead_mask[i]) e->dead_count++;
            if (params->use_dead_prune && (dead_mask[i] || cap_for[opp_c][i])) {
                e->root_prune_mask[i] = 1;
            }
        }
    }

    if (params->use_hsearch_root && n_stones >= 8 && n_empty > 1) {
        double vc_sec = (params->root_vc_ms > 0.5f ? (double)params->root_vc_ms : 12.0) * 0.001;
        VCResult self_vc = hex_vc_solve(e->vc_ws, e->base_board, dead_mask, player_to_move, vc_sec * 0.55);
        if (self_vc.has_vc_win) e->vc_flags |= 4;
        if (self_vc.has_sc_win && self_vc.win_move >= 0 && e->base_board[self_vc.win_move] == HEX_EMPTY) {
            e->vc_flags |= 1;
            e->instant_win_move = self_vc.win_move;
            return 1;
        }
        uint8_t opp = (uint8_t)(player_to_move == HEX_RED ? HEX_BLUE : HEX_RED);
        VCResult opp_vc = hex_vc_solve(e->vc_ws, e->base_board, dead_mask, opp, vc_sec * 0.45);
        if (opp_vc.has_vc_win) e->vc_flags |= 8;
        if (opp_vc.has_sc_win) {
            int mp_cnt = 0;
            for (int i = 0; i < HEX_TOTAL; i++) {
                if (e->base_board[i] == HEX_EMPTY && b121_test(opp_vc.mustplay, i)) mp_cnt++;
            }
            if (mp_cnt > 0 && mp_cnt < n_empty) {
                e->root_has_mustplay = 1;
                e->root_mustplay = opp_vc.mustplay;
                e->mustplay_size = mp_cnt;
                e->vc_flags |= 2;
            }
        }
    }

    /* Lookup or allocate root in Zobrist DAG TT; compact reachable subtree before ever resetting! */
    uint64_t rhash = compute_board_hash(e->base_board, player_to_move);
    int32_t rid = tt_find(e, rhash, player_to_move);
    if (rid >= 0) {
        if (e->node_used > (e->node_cap * 2) / 3 || e->edge_used > (e->edge_cap * 2) / 3) {
            rid = compact_dag_to_root(e, rid);
        }
    } else if (e->node_used > (e->node_cap * 3) / 4 || e->edge_used > (e->edge_cap * 3) / 4) {
        hex_puct_reset(e);
    }
    if (rid >= 0) {
        e->reused_visits = (int32_t)e->nodes[rid].visits;
        e->tt_hits++;
        /* If root had Mustplay or inferior prune discovered now, filter root edges safely */
        if (e->nodes[rid].state == NODE_EXPANDED &&
            (e->root_has_mustplay || params->use_dead_prune)) {
            PuctNode *rn = &e->nodes[rid];
            PuctEdge *ed = &e->edges[rn->edge_off];
            int write = 0;
            float psum = 0.0f;
            for (int i = 0; i < (int)rn->n_edges; i++) {
                int mv = (int)ed[i].move_idx;
                int keep = e->root_has_mustplay ? b121_test(e->root_mustplay, mv) : !e->root_prune_mask[mv];
                if (keep) {
                    ed[write++] = ed[i];
                    psum += ed[i].prior;
                }
            }
            if (write > 0 && write < (int)rn->n_edges) {
                rn->n_edges = (uint8_t)write;
                if (psum > 1e-8f) {
                    for (int i = 0; i < write; i++) ed[i].prior /= psum;
                }
            }
        }
        /* Reset noise flag so self-play can refresh Dirichlet if requested */
        e->nodes[rid].has_noise = 0;
        if (e->nodes[rid].state == NODE_EXPANDED) {
            apply_root_dirichlet(e, &e->nodes[rid]);
        }
    } else {
        rid = alloc_puct_node(e, rhash, player_to_move);
        e->reused_visits = 0;
    }
    e->root_id = rid;
    return 0;
}

/* ----------------------------- Batch Collect API ------------------------- */

static int select_puct_edge(const HexPuctEngine *e, int32_t node_id, int is_root) {
    const PuctNode *n = &e->nodes[node_id];
    const PuctEdge *ed = &e->edges[n->edge_off];
    uint8_t to_m = n->to_move;
    uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);

    uint32_t parent_n = n->visits + (uint32_t)n->vloss;
    float cpuct = e->params.cpuct_init +
        logf(((float)parent_n + e->params.cpuct_base + 1.0f) / e->params.cpuct_base);
    float sqrt_n = sqrtf((float)(parent_n > 0u ? parent_n : 1u));

    float parent_q = (n->visits > 0u) ? (n->value_sum / (float)n->visits) : n->nn_value;
    float visited_policy = 0.0f;
    for (int i = 0; i < (int)n->n_edges; i++) {
        if (ed[i].visits > 0u || ed[i].vloss > 0u) visited_policy += ed[i].prior;
    }
    float fpu_red = is_root ? e->params.root_fpu_reduction : e->params.fpu_reduction;
    float fpu_val = parent_q - fpu_red * sqrtf(visited_policy);
    if (fpu_val < 0.02f) fpu_val = 0.02f;

    float vloss_w = e->params.vloss_weight;
    int best_i = -1;
    float best_score = -1e9f;
    int fallback_i = -1;
    uint32_t fallback_v = 0;

    for (int i = 0; i < (int)n->n_edges; i++) {
        uint8_t pw = ed[i].proven_winner;
        if (pw == 0 && ed[i].child_id >= 0) pw = e->nodes[ed[i].child_id].proven_winner;
        if (pw == to_m) return i;
        if (pw == opp) {
            if (fallback_i < 0 || ed[i].visits > fallback_v) {
                fallback_i = i;
                fallback_v = ed[i].visits;
            }
            continue;
        }
        float base_v = (float)ed[i].visits;
        float v_eff = base_v + vloss_w * (float)ed[i].vloss;
        float q;
        if (ed[i].child_id >= 0 && e->nodes[ed[i].child_id].visits > 0u) {
            const PuctNode *cn = &e->nodes[ed[i].child_id];
            float dag_q = 1.0f - (cn->value_sum / (float)cn->visits);
            if (base_v > 0.0f && cn->visits > ed[i].visits) {
                /* Share richer transposition-table DAG Q across all parents while keeping vloss */
                q = (dag_q * base_v) / v_eff;
            } else if (v_eff > 0.0f) {
                q = ed[i].wins / v_eff;
            } else {
                q = dag_q;
            }
        } else {
            q = (v_eff > 0.0f) ? (ed[i].wins / v_eff) : fpu_val;
        }
        float u = cpuct * ed[i].prior * sqrt_n / (1.0f + base_v + (float)ed[i].vloss);
        float sc = q + u;
        if (sc > best_score) {
            best_score = sc;
            best_i = i;
        }
    }
    return (best_i >= 0) ? best_i : fallback_i;
}

HEX_API int hex_puct_collect_batch_slot(
    HexPuctEngine *e,
    int32_t slot,
    int32_t max_batch,
    float *out_planes
) {
    if (!e || e->root_id < 0 || !out_planes || max_batch <= 0) return 0;
    if (slot < 0 || slot >= PUCT_NUM_SLOTS) return 0;
    if (max_batch > PUCT_MAX_BATCH) max_batch = PUCT_MAX_BATCH;
    if (e->nodes[e->root_id].proven_winner == e->root_player) return 0;
    if (e->pending_cnt[slot] > 0 || e->collision_cnt[slot] > 0) {
        abort_pending_slot(e, slot);
    }
    /* If root itself is still pending in the other slot, cannot expand children yet */
    if (e->nodes[e->root_id].state == NODE_PENDING) return 0;

    int n_planes = (e->params.n_planes >= 16) ? 16 : 12;
    int max_attempts = max_batch * 3;
    uint8_t board[HEX_TOTAL];
    uint16_t red_row[HEX_N];
    uint16_t blue_col[HEX_N];

    for (int attempt = 0; attempt < max_attempts && e->pending_cnt[slot] < max_batch; attempt++) {
        if (e->node_used >= e->node_cap - 16 || e->edge_used >= e->edge_cap - 256) break;
        if (e->nodes[e->root_id].proven_winner == e->root_player) break;

        memcpy(board, e->base_board, HEX_TOTAL);
        memcpy(red_row, e->base_red_row, sizeof(red_row));
        memcpy(blue_col, e->base_blue_col, sizeof(blue_col));
        int red_cnt = e->base_red_cnt;
        int blue_cnt = e->base_blue_cnt;
        int last_idx = e->base_last_idx;
        uint64_t hash = e->nodes[e->root_id].hash;

        int32_t path_nodes[HEX_TOTAL + 2];
        int32_t path_edges[HEX_TOTAL + 2];
        int path_len = 0;

        int32_t cur_id = e->root_id;
        path_nodes[path_len++] = cur_id;
        e->nodes[cur_id].vloss++;

        while (1) {
            PuctNode *cur = &e->nodes[cur_id];

            /* Already proven win/loss -> instant terminal backprop, no GPU needed */
            if (cur->proven_winner != 0) {
                float leaf_v = (cur->proven_winner == cur->to_move) ? 1.0f : 0.0f;
                backprop_value(e, path_nodes, path_edges, path_len, leaf_v, 1);
                e->terminal_hits++;
                break;
            }

            if (cur->state == NODE_UNEXPANDED) {
                cur->state = NODE_PENDING;
                int pidx = e->pending_cnt[slot];
                PendingLeaf *pl = &e->pending[slot][pidx];
                pl->node_id = cur_id;
                pl->path_len = path_len;
                memcpy(pl->path_nodes, path_nodes, (size_t)path_len * sizeof(int32_t));
                if (path_len > 1) {
                    memcpy(pl->path_edges, path_edges, (size_t)(path_len - 1) * sizeof(int32_t));
                }
                memcpy(pl->board, board, HEX_TOTAL);
                pl->to_move = cur->to_move;
                pl->use_mustplay = (uint8_t)((cur_id == e->root_id) ? e->root_has_mustplay : 0);
                pl->mustplay = e->root_mustplay;

                hex_encode_canonical_c(
                    board, cur->to_move, last_idx, n_planes,
                    out_planes + (size_t)pidx * (size_t)n_planes * HEX_TOTAL
                );
                e->pending_cnt[slot]++;
                break;
            }

            if (cur->state == NODE_PENDING) {
                /* Collision with an earlier in-flight leaf (same or other slot): soft vloss */
                if (e->collision_cnt[slot] < PUCT_MAX_COLLISIONS) {
                    CollisionPath *cp = &e->collisions[slot][e->collision_cnt[slot]++];
                    cp->path_len = path_len;
                    memcpy(cp->path_nodes, path_nodes, (size_t)path_len * sizeof(int32_t));
                    if (path_len > 1) {
                        memcpy(cp->path_edges, path_edges, (size_t)(path_len - 1) * sizeof(int32_t));
                    }
                } else {
                    revert_vloss(e, path_nodes, path_edges, path_len);
                }
                break;
            }

            /* Expanded node: optional internal H-Search once when crossing internal_vc_visits */
            if (e->params.use_hsearch_internal && !cur->vc_checked &&
                cur_id != e->root_id && (int)cur->visits >= e->params.internal_vc_visits &&
                (red_cnt + blue_cnt) >= 12) {
                cur->vc_checked = 1;
                uint8_t dmask[HEX_TOTAL];
                memset(dmask, 0, sizeof(dmask));
                for (int i = 0; i < HEX_TOTAL; i++) {
                    if (board[i] == HEX_EMPTY && is_dead_cell_c(board, i)) dmask[i] = 1;
                }
                double ivc_sec = (e->params.internal_vc_ms > 0.2f ? (double)e->params.internal_vc_ms : 1.5) * 0.001;
                VCResult svc = hex_vc_solve(e->vc_ws, board, dmask, cur->to_move, ivc_sec * 0.55);
                if (svc.has_vc_win || svc.has_sc_win) {
                    cur->proven_winner = cur->to_move;
                    backprop_value(e, path_nodes, path_edges, path_len, 1.0f, 1);
                    e->terminal_hits++;
                    break;
                }
                uint8_t opp = (uint8_t)(cur->to_move == HEX_RED ? HEX_BLUE : HEX_RED);
                VCResult ovc = hex_vc_solve(e->vc_ws, board, dmask, opp, ivc_sec * 0.45);
                if (ovc.has_vc_win) {
                    cur->proven_winner = opp;
                    backprop_value(e, path_nodes, path_edges, path_len, 0.0f, 1);
                    e->terminal_hits++;
                    break;
                }
                /* Index-preserving Mustplay pruning: mark non-mustplay edges as proven loss for opp */
                if (ovc.has_sc_win && cur->n_edges > 1) {
                    PuctEdge *ed = &e->edges[cur->edge_off];
                    int keep_cnt = 0;
                    float psum = 0.0f;
                    for (int i = 0; i < (int)cur->n_edges; i++) {
                        if (b121_test(ovc.mustplay, ed[i].move_idx)) {
                            keep_cnt++;
                            psum += ed[i].prior;
                        }
                    }
                    if (keep_cnt > 0 && keep_cnt < (int)cur->n_edges) {
                        for (int i = 0; i < (int)cur->n_edges; i++) {
                            if (b121_test(ovc.mustplay, ed[i].move_idx)) {
                                if (psum > 1e-8f) ed[i].prior /= psum;
                            } else {
                                ed[i].proven_winner = opp;
                                ed[i].prior = 0.0f;
                            }
                        }
                        update_solver_upward(e, cur_id);
                        if (cur->proven_winner != 0) {
                            float leaf_v = (cur->proven_winner == cur->to_move) ? 1.0f : 0.0f;
                            backprop_value(e, path_nodes, path_edges, path_len, leaf_v, 1);
                            e->terminal_hits++;
                            break;
                        }
                    }
                }
            }

            if (cur->n_edges == 0) {
                revert_vloss(e, path_nodes, path_edges, path_len);
                break;
            }

            int ei = select_puct_edge(e, cur_id, cur_id == e->root_id);
            if (ei < 0) {
                revert_vloss(e, path_nodes, path_edges, path_len);
                break;
            }
            int32_t abs_eid = cur->edge_off + ei;
            PuctEdge *ed = &e->edges[abs_eid];
            uint8_t mover = cur->to_move;
            uint8_t next_p = (uint8_t)(mover == HEX_RED ? HEX_BLUE : HEX_RED);
            int mv = (int)ed->move_idx;
            int r = mv / HEX_N, q = mv % HEX_N;

            board[mv] = mover;
            hash ^= g_zobrist_side[mover] ^ g_zobrist_side[next_p] ^ g_zobrist[mover][mv];
            last_idx = mv;
            if (mover == HEX_RED) {
                red_cnt++;
                red_row[r] |= (uint16_t)(1u << q);
            } else {
                blue_cnt++;
                blue_col[q] |= (uint16_t)(1u << r);
            }

            int32_t cid = ed->child_id;
            if (cid < 0) {
                cid = tt_find(e, hash, next_p);
                if (cid >= 0) {
                    e->tt_hits++;
                } else {
                    cid = alloc_puct_node(e, hash, next_p);
                    if (cid < 0) {
                        revert_vloss(e, path_nodes, path_edges, path_len);
                        break;
                    }
                    /* Immediate terminal win check on newly created child */
                    if ((mover == HEX_RED && red_cnt >= HEX_N && red_won_bitboard(red_row)) ||
                        (mover == HEX_BLUE && blue_cnt >= HEX_N && blue_won_bitboard(blue_col))) {
                        e->nodes[cid].proven_winner = mover;
                        e->nodes[cid].state = NODE_EXPANDED;
                        ed->proven_winner = mover;
                    }
                }
                ed->child_id = cid;
            }

            ed->vloss++;
            path_edges[path_len - 1] = abs_eid;
            path_nodes[path_len++] = cid;
            e->nodes[cid].vloss++;
            cur_id = cid;
        }
    }
    return e->pending_cnt[slot];
}

HEX_API int hex_puct_collect_batch(
    HexPuctEngine *e,
    int32_t max_batch,
    float *out_planes
) {
    return hex_puct_collect_batch_slot(e, 0, max_batch, out_planes);
}

/* ----------------------------- Batch Apply API --------------------------- */

HEX_API int hex_puct_apply_batch_slot(
    HexPuctEngine *e,
    int32_t slot,
    int32_t batch_count,
    const float *policy_logits_flat, /* [batch_count, 121] canonical frame */
    const float *values_flat         /* [batch_count] in [-1, +1] from leaf to_move view */
) {
    if (!e || slot < 0 || slot >= PUCT_NUM_SLOTS) return -1;
    int cnt = (batch_count < e->pending_cnt[slot]) ? batch_count : e->pending_cnt[slot];
    float inv_temp = (e->params.policy_temp > 0.05f) ? (1.0f / e->params.policy_temp) : 1.0f;

    for (int k = 0; k < cnt; k++) {
        PendingLeaf *pl = &e->pending[slot][k];
        PuctNode *n = &e->nodes[pl->node_id];
        const float *logits = policy_logits_flat + (size_t)k * HEX_TOTAL;
        float val01 = 0.5f * (1.0f + values_flat[k]);
        if (val01 < 0.0f) val01 = 0.0f;
        if (val01 > 1.0f) val01 = 1.0f;
        n->nn_value = val01;

        /* Collect legal moves (pruning exact dead cells and honoring Mustplay if set) */
        uint8_t moves[HEX_TOTAL];
        float raw_l[HEX_TOTAL];
        int n_mv = 0;

        int is_root_leaf = (pl->node_id == e->root_id);
        for (int mv = 0; mv < HEX_TOTAL; mv++) {
            if (pl->board[mv] != HEX_EMPTY) continue;
            if (pl->use_mustplay && !b121_test(pl->mustplay, mv)) continue;
            if (e->params.use_dead_prune && !pl->use_mustplay) {
                if (is_root_leaf ? e->root_prune_mask[mv] : is_dead_cell_c(pl->board, mv)) continue;
            }
            int r = mv / HEX_N, q = mv % HEX_N;
            int cidx = (pl->to_move == HEX_RED) ? mv : (q * HEX_N + r);
            moves[n_mv] = (uint8_t)mv;
            raw_l[n_mv] = logits[cidx] * inv_temp;
            n_mv++;
        }
        /* Safety fallback if all empties were dead */
        if (n_mv == 0) {
            for (int mv = 0; mv < HEX_TOTAL; mv++) {
                if (pl->board[mv] != HEX_EMPTY) continue;
                int r = mv / HEX_N, q = mv % HEX_N;
                int cidx = (pl->to_move == HEX_RED) ? mv : (q * HEX_N + r);
                moves[n_mv] = (uint8_t)mv;
                raw_l[n_mv] = logits[cidx] * inv_temp;
                n_mv++;
            }
        }

        if (n_mv > 0 && e->edge_used + n_mv <= e->edge_cap) {
            float max_l = raw_l[0];
            for (int i = 1; i < n_mv; i++) if (raw_l[i] > max_l) max_l = raw_l[i];
            float sum_e = 0.0f;
            float probs[HEX_TOTAL];
            for (int i = 0; i < n_mv; i++) {
                probs[i] = expf(raw_l[i] - max_l);
                sum_e += probs[i];
            }
            float inv_s = (sum_e > 1e-12f) ? (1.0f / sum_e) : (1.0f / (float)n_mv);

            n->edge_off = e->edge_used;
            n->n_edges = (uint8_t)n_mv;
            PuctEdge *ed = &e->edges[e->edge_used];
            for (int i = 0; i < n_mv; i++) {
                ed[i].child_id = -1;
                ed[i].visits = 0;
                ed[i].wins = 0.0f;
                ed[i].prior = probs[i] * inv_s;
                ed[i].vloss = 0;
                ed[i].move_idx = moves[i];
                ed[i].proven_winner = 0;
            }
            e->edge_used += n_mv;
            n->state = NODE_EXPANDED;
            if (pl->node_id == e->root_id) {
                apply_root_dirichlet(e, n);
            }
        } else {
            n->state = NODE_EXPANDED;
            n->n_edges = 0;
        }

        backprop_value(e, pl->path_nodes, pl->path_edges, pl->path_len, val01, 1);
        e->new_evals++;
    }

    /* Revert virtual losses for any in-batch collisions in this slot */
    for (int i = 0; i < e->collision_cnt[slot]; i++) {
        CollisionPath *cp = &e->collisions[slot][i];
        revert_vloss(e, cp->path_nodes, cp->path_edges, cp->path_len);
    }
    e->pending_cnt[slot] = 0;
    e->collision_cnt[slot] = 0;
    return 0;
}

HEX_API int hex_puct_apply_batch(
    HexPuctEngine *e,
    int32_t batch_count,
    const float *policy_logits_flat,
    const float *values_flat
) {
    return hex_puct_apply_batch_slot(e, 0, batch_count, policy_logits_flat, values_flat);
}

/* ----------------------------- Result Export API ------------------------- */

/*
 * out_meta[0] = total_root_visits
 * out_meta[1] = new_gpu_evals
 * out_meta[2] = reused_visits
 * out_meta[3] = root_proven_winner
 * out_meta[4] = vc_flags
 * out_meta[5] = dead_count
 * out_meta[6] = mustplay_size
 * out_meta[7] = tt_hits
 * out_meta[8] = terminal_hits
 * out_meta[9] = instant_win_move (-1 if none)
 * out_root_q  = float* root win probability [0, 1]
 */
HEX_API int hex_puct_get_result(
    const HexPuctEngine *e,
    uint32_t *out_visits,
    float *out_wins,
    uint8_t *out_proven,
    int32_t *out_pv,      /* length 16, filled with -1 after end */
    int32_t *out_meta,    /* length 10 */
    float *out_root_q
) {
    if (!e || !out_visits || !out_wins || !out_proven || !out_meta) return -1;
    memset(out_visits, 0, HEX_TOTAL * sizeof(uint32_t));
    memset(out_wins, 0, HEX_TOTAL * sizeof(float));
    memset(out_proven, 0, HEX_TOTAL * sizeof(uint8_t));
    if (out_pv) {
        for (int i = 0; i < 16; i++) out_pv[i] = -1;
    }

    if (e->instant_win_move >= 0) {
        out_visits[e->instant_win_move] = 1;
        out_wins[e->instant_win_move] = 1.0f;
        out_proven[e->instant_win_move] = e->root_player;
        if (out_pv) out_pv[0] = e->instant_win_move;
        if (out_root_q) *out_root_q = 1.0f;
        out_meta[0] = 1;
        out_meta[1] = 0;
        out_meta[2] = 0;
        out_meta[3] = (int32_t)e->root_player;
        out_meta[4] = e->vc_flags;
        out_meta[5] = e->dead_count;
        out_meta[6] = 1;
        out_meta[7] = e->tt_hits;
        out_meta[8] = 0;
        out_meta[9] = e->instant_win_move;
        return 0;
    }

    if (e->root_id < 0) return -1;
    const PuctNode *root = &e->nodes[e->root_id];
    if (root->state == NODE_EXPANDED && root->n_edges > 0) {
        const PuctEdge *ed = &e->edges[root->edge_off];
        for (int i = 0; i < (int)root->n_edges; i++) {
            int mv = (int)ed[i].move_idx;
            out_visits[mv] = ed[i].visits;
            float w = ed[i].wins;
            if (ed[i].visits > 0u && ed[i].child_id >= 0) {
                const PuctNode *cn = &e->nodes[ed[i].child_id];
                if (cn->visits > ed[i].visits) {
                    w = (1.0f - (cn->value_sum / (float)cn->visits)) * (float)ed[i].visits;
                }
            }
            out_wins[mv] = w;
            uint8_t pw = ed[i].proven_winner;
            if (pw == 0 && ed[i].child_id >= 0) pw = e->nodes[ed[i].child_id].proven_winner;
            out_proven[mv] = pw;
        }
    }

    /* Extract Principal Variation (up to 16 plies) */
    if (out_pv) {
        int32_t cur_id = e->root_id;
        for (int d = 0; d < 16 && cur_id >= 0; d++) {
            const PuctNode *cn = &e->nodes[cur_id];
            if (cn->state != NODE_EXPANDED || cn->n_edges == 0) break;
            const PuctEdge *ed = &e->edges[cn->edge_off];
            uint8_t to_m = cn->to_move;
            uint8_t opp = (uint8_t)(to_m == HEX_RED ? HEX_BLUE : HEX_RED);
            int best_i = -1;
            int best_rank = -1;
            uint32_t best_v = 0;
            float best_q = -1.0f;
            for (int i = 0; i < (int)cn->n_edges; i++) {
                uint8_t pw = ed[i].proven_winner;
                if (pw == 0 && ed[i].child_id >= 0) pw = e->nodes[ed[i].child_id].proven_winner;
                int rank = (pw == to_m) ? 2 : ((pw == opp) ? 0 : 1);
                float q = ed[i].visits > 0 ? (ed[i].wins / (float)ed[i].visits) : 0.0f;
                if (best_i < 0 || rank > best_rank ||
                    (rank == best_rank && (ed[i].visits > best_v ||
                                           (ed[i].visits == best_v && q > best_q)))) {
                    best_i = i;
                    best_rank = rank;
                    best_v = ed[i].visits;
                    best_q = q;
                }
            }
            if (best_i < 0 || (best_v == 0 && best_rank < 2)) break;
            out_pv[d] = (int32_t)ed[best_i].move_idx;
            cur_id = ed[best_i].child_id;
        }
    }

    if (out_root_q) {
        *out_root_q = (root->visits > 0u) ? (root->value_sum / (float)root->visits) : root->nn_value;
    }
    out_meta[0] = (int32_t)root->visits;
    out_meta[1] = e->new_evals;
    out_meta[2] = e->reused_visits;
    out_meta[3] = (int32_t)root->proven_winner;
    out_meta[4] = e->vc_flags;
    out_meta[5] = e->dead_count;
    out_meta[6] = e->mustplay_size;
    out_meta[7] = e->tt_hits;
    out_meta[8] = e->terminal_hits;
    out_meta[9] = -1;
    return 0;
}
