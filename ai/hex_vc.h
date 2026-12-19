/*
 * hex_vc.h - Exact 121-bit H-Search (VC/SC) & Inferior Cell Analysis (C11)
 *
 * Included by hex_mcts_core.c after constants and read-only tables.
 *
 * Design highlights:
 *  - Connected components of `color` stones (plus EDGE1 / EDGE2) are kept as
 *    first-class supernodes (`is_stone[u] == 1`), so AND-over-stone combines
 *    arbitrary-length bridge chains (e1 - {p1,p2} - M1 - {q1,q2} - M2 - e2)
 *    with exact disjointness of 121-bit empty-cell carriers!
 *  - Globally dead cells (the 3 exact color-independent ring patterns; corners
 *    excluded) are removed from the VC graph.
 *  - Exact captured pairs ({x, y} sealed-except-partner, corners excluded) are
 *    exposed via hex_analyze_inferior() for safe candidate pruning/ordering.
 *  - Strictly zero heap allocation during search; VCWorkspace is owned once
 *    per engine handle.
 */
#ifndef HEX_VC_H
#define HEX_VC_H

#include <stdint.h>
#include <string.h>

#define VC_MAX_NODES 128
#define VC_MAX_LIST 8

typedef struct {
    uint64_t lo;
    uint64_t hi;
} Bit121;

static inline Bit121 b121_zero(void) {
    Bit121 r = {0ULL, 0ULL};
    return r;
}

static inline int b121_is_zero(Bit121 a) {
    return (a.lo | a.hi) == 0ULL;
}

static inline int b121_test(Bit121 a, int idx) {
    if (idx < 0 || idx >= HEX_TOTAL) return 0;
    return (idx < 64) ? (int)((a.lo >> idx) & 1ULL)
                      : (int)((a.hi >> (idx - 64)) & 1ULL);
}

static inline void b121_set(Bit121 *a, int idx) {
    if (idx < 0 || idx >= HEX_TOTAL) return;
    if (idx < 64) a->lo |= (1ULL << idx);
    else a->hi |= (1ULL << (idx - 64));
}

static inline Bit121 b121_bit(int idx) {
    Bit121 r = {0ULL, 0ULL};
    if (idx >= 0 && idx < HEX_TOTAL) {
        if (idx < 64) r.lo = (1ULL << idx);
        else r.hi = (1ULL << (idx - 64));
    }
    return r;
}

static inline int b121_disjoint(Bit121 a, Bit121 b) {
    return ((a.lo & b.lo) | (a.hi & b.hi)) == 0ULL;
}

static inline Bit121 b121_or(Bit121 a, Bit121 b) {
    Bit121 r = {a.lo | b.lo, a.hi | b.hi};
    return r;
}

static inline Bit121 b121_and(Bit121 a, Bit121 b) {
    Bit121 r = {a.lo & b.lo, a.hi & b.hi};
    return r;
}

static inline int b121_subset(Bit121 a, Bit121 b) {
    return ((a.lo & ~b.lo) | (a.hi & ~b.hi)) == 0ULL;
}

static inline int b121_popcount(Bit121 a) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(a.lo) + __builtin_popcountll(a.hi);
#else
    int cnt = 0;
    uint64_t x = a.lo;
    while (x) { x &= x - 1; cnt++; }
    x = a.hi;
    while (x) { x &= x - 1; cnt++; }
    return cnt;
#endif
}

/* --------------------- Exact Inferior Cell Analysis ---------------------- */

static inline int cell_sealed_except(const uint8_t board[HEX_TOTAL], int idx,
                                     int partner, uint8_t c) {
    if (g_is_corner[idx] || board[idx] != HEX_EMPTY) return 0;
    int non_c_pos[6];
    int non_c_cnt = 0;
    int saw_partner = 0;
    for (int d = 0; d < 6; d++) {
        uint8_t ref = g_ring[idx][d];
        if ((int)ref == partner) {
            saw_partner = 1;
            continue;
        }
        uint8_t col = (ref == 255) ? HEX_RED : ((ref == 254) ? HEX_BLUE : board[ref]);
        if (col != c) {
            non_c_pos[non_c_cnt++] = d;
        }
    }
    if (!saw_partner) return 0;
    if (non_c_cnt <= 1) return 1;
    if (non_c_cnt == 2) {
        int diff = (non_c_pos[1] - non_c_pos[0] + 6) % 6;
        return (diff == 1 || diff == 5);
    }
    return 0;
}

static void hex_analyze_inferior(const uint8_t board[HEX_TOTAL],
                                 uint8_t dead_mask[HEX_TOTAL],
                                 uint8_t cap_for[3][HEX_TOTAL],
                                 int8_t cap_partner[3][HEX_TOTAL]) {
    memset(dead_mask, 0, HEX_TOTAL);
    memset(cap_for, 0, 3 * HEX_TOTAL);
    memset(cap_partner, -1, 3 * HEX_TOTAL);

    for (int i = 0; i < HEX_TOTAL; i++) {
        if (board[i] == HEX_EMPTY && is_dead_cell_c(board, i)) {
            dead_mask[i] = 1;
        }
    }

    for (int c = HEX_RED; c <= HEX_BLUE; c++) {
        for (int x = 0; x < HEX_TOTAL; x++) {
            if (board[x] != HEX_EMPTY || dead_mask[x] || g_is_corner[x]) continue;
            if (cap_for[c][x]) continue;
            int cnt = g_nb_cnt[x];
            for (int k = 0; k < cnt; k++) {
                int y = (int)g_nb[x][k];
                if (y <= x) continue;
                if (board[y] != HEX_EMPTY || dead_mask[y] || g_is_corner[y]) continue;
                if (cap_for[c][y]) continue;
                if (cell_sealed_except(board, x, y, (uint8_t)c) &&
                    cell_sealed_except(board, y, x, (uint8_t)c)) {
                    cap_for[c][x] = 1;
                    cap_for[c][y] = 1;
                    cap_partner[c][x] = (int8_t)y;
                    cap_partner[c][y] = (int8_t)x;
                    break;
                }
            }
        }
    }
}

/* --------------------- Bounded H-Search (VC/SC Engine) ------------------- */

typedef struct {
    Bit121 carriers[VC_MAX_LIST];
    int8_t keys[VC_MAX_LIST]; /* -1 for VC, board cell idx 0..120 for SC */
    uint8_t count;
} VCList;

typedef struct {
    int has_vc_win;
    int has_sc_win;
    int win_move;    /* 1-move winning cell if has_sc_win */
    Bit121 mustplay; /* intersection of all found winning SC carriers */
    int sc_win_count;
} VCResult;

typedef struct {
    VCList vc[VC_MAX_NODES][VC_MAX_NODES];
    VCList sc[VC_MAX_NODES][VC_MAX_NODES];
    uint8_t is_stone[VC_MAX_NODES]; /* 1 = EDGE1/EDGE2 or interior color component */
    int8_t node_cell[VC_MAX_NODES]; /* >=0 for empty cell, -1 for edge/component */
    int n_nodes;
    int n_stone_nodes;
    int edge1;
    int edge2;
} VCWorkspace;

static inline int vc_list_insert(VCList *lst, Bit121 carrier, int8_t key) {
    for (int i = 0; i < (int)lst->count; i++) {
        if (b121_subset(lst->carriers[i], carrier)) return 0;
    }
    int write = 0;
    for (int i = 0; i < (int)lst->count; i++) {
        if (!b121_subset(carrier, lst->carriers[i])) {
            lst->carriers[write] = lst->carriers[i];
            lst->keys[write] = lst->keys[i];
            write++;
        }
    }
    lst->count = (uint8_t)write;
    if (lst->count < VC_MAX_LIST) {
        lst->carriers[lst->count] = carrier;
        lst->keys[lst->count] = key;
        lst->count++;
        return 1;
    }
    int new_sz = b121_popcount(carrier);
    int max_i = 0;
    int max_sz = b121_popcount(lst->carriers[0]);
    for (int i = 1; i < VC_MAX_LIST; i++) {
        int sz = b121_popcount(lst->carriers[i]);
        if (sz > max_sz) { max_sz = sz; max_i = i; }
    }
    if (new_sz < max_sz) {
        lst->carriers[max_i] = carrier;
        lst->keys[max_i] = key;
        return 1;
    }
    return 0;
}

static inline int vc_add_vc(VCWorkspace *ws, int u, int v, Bit121 c) {
    if (u == v) return 0;
    if (u > v) { int t = u; u = v; v = t; }
    return vc_list_insert(&ws->vc[u][v], c, -1);
}

static inline int vc_add_sc(VCWorkspace *ws, int u, int v, Bit121 c, int8_t key) {
    if (u == v) return 0;
    if (u > v) { int t = u; u = v; v = t; }
    return vc_list_insert(&ws->sc[u][v], c, key);
}

static inline int vc_dsu_find(int parent[123], int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static VCResult hex_vc_solve(VCWorkspace *ws,
                             const uint8_t board[HEX_TOTAL],
                             const uint8_t dead_mask[HEX_TOTAL],
                             uint8_t color,
                             double budget_sec) {
    VCResult res;
    res.has_vc_win = 0;
    res.has_sc_win = 0;
    res.win_move = -1;
    res.mustplay = b121_zero();
    res.sc_win_count = 0;

    double deadline = hex_now_sec() + budget_sec;
    int parent[123];
    for (int i = 0; i < 123; i++) parent[i] = i;

    const int E1_RAW = 121, E2_RAW = 122;
    for (int i = 0; i < HEX_TOTAL; i++) {
        if (board[i] != color) continue;
        int r = i / HEX_N, q = i % HEX_N;
        if ((color == HEX_RED && r == 0) || (color == HEX_BLUE && q == 0)) {
            int a = vc_dsu_find(parent, i), b = vc_dsu_find(parent, E1_RAW);
            if (a != b) parent[a] = b;
        }
        if ((color == HEX_RED && r == HEX_N - 1) || (color == HEX_BLUE && q == HEX_N - 1)) {
            int a = vc_dsu_find(parent, i), b = vc_dsu_find(parent, E2_RAW);
            if (a != b) parent[a] = b;
        }
        int cnt = g_nb_cnt[i];
        for (int k = 0; k < cnt; k++) {
            int nb = (int)g_nb[i][k];
            if (board[nb] == color) {
                int a = vc_dsu_find(parent, i), b = vc_dsu_find(parent, nb);
                if (a != b) parent[a] = b;
            }
        }
    }
    int r1 = vc_dsu_find(parent, E1_RAW);
    int r2 = vc_dsu_find(parent, E2_RAW);
    if (r1 == r2) {
        res.has_vc_win = 1;
        return res;
    }

    /* Map supernodes: 0 = EDGE1, 1 = EDGE2, 2..n_stone_nodes-1 = interior stone comps,
       n_stone_nodes..n_nodes-1 = non-dead empty cells. */
    int comp_to_node[123];
    for (int i = 0; i < 123; i++) comp_to_node[i] = -1;
    ws->n_nodes = 0;
    ws->edge1 = 0;
    ws->edge2 = 1;
    comp_to_node[r1] = 0;
    ws->is_stone[0] = 1;
    ws->node_cell[0] = -1;
    comp_to_node[r2] = 1;
    ws->is_stone[1] = 1;
    ws->node_cell[1] = -1;
    ws->n_nodes = 2;

    for (int i = 0; i < HEX_TOTAL; i++) {
        if (board[i] != color) continue;
        int rt = vc_dsu_find(parent, i);
        if (comp_to_node[rt] < 0) {
            if (ws->n_nodes >= VC_MAX_NODES) break;
            comp_to_node[rt] = ws->n_nodes;
            ws->is_stone[ws->n_nodes] = 1;
            ws->node_cell[ws->n_nodes] = -1;
            ws->n_nodes++;
        }
    }
    ws->n_stone_nodes = ws->n_nodes;

    int cell_to_node[HEX_TOTAL];
    for (int i = 0; i < HEX_TOTAL; i++) cell_to_node[i] = -1;
    for (int i = 0; i < HEX_TOTAL; i++) {
        if (board[i] == HEX_EMPTY && !dead_mask[i]) {
            if (ws->n_nodes >= VC_MAX_NODES) break;
            cell_to_node[i] = ws->n_nodes;
            ws->is_stone[ws->n_nodes] = 0;
            ws->node_cell[ws->n_nodes] = (int8_t)i;
            ws->n_nodes++;
        }
    }

    int N = ws->n_nodes;
    int NS = ws->n_stone_nodes;
    for (int u = 0; u < N; u++) {
        for (int v = u + 1; v < N; v++) {
            ws->vc[u][v].count = 0;
            ws->sc[u][v].count = 0;
        }
    }

    /* Seed base 0-carrier VCs from board adjacency */
    Bit121 empty_c = b121_zero();
    for (int u = NS; u < N; u++) {
        int cell = (int)ws->node_cell[u];
        int r = cell / HEX_N, q = cell % HEX_N;
        if ((color == HEX_RED && r == 0) || (color == HEX_BLUE && q == 0)) {
            vc_add_vc(ws, 0, u, empty_c);
        }
        if ((color == HEX_RED && r == HEX_N - 1) || (color == HEX_BLUE && q == HEX_N - 1)) {
            vc_add_vc(ws, 1, u, empty_c);
        }
        int cnt = g_nb_cnt[cell];
        for (int k = 0; k < cnt; k++) {
            int nb = (int)g_nb[cell][k];
            if (board[nb] == HEX_EMPTY && cell_to_node[nb] >= 0) {
                vc_add_vc(ws, u, cell_to_node[nb], empty_c);
            } else if (board[nb] == color) {
                int sn = comp_to_node[vc_dsu_find(parent, nb)];
                if (sn >= 0) vc_add_vc(ws, sn, u, empty_c);
            }
        }
    }

    /* Fast H-Search closure:
       1) Stone-pair <-> stone-pair 1-empty SCs -> disjoint OR -> exact stone bridges!
       2) AND-over-stone-supernodes chains arbitrary bridge lengths directly!
       3) AND-over-empty propagates edge/stone VCs to discover multi-move wins! */
    int max_rounds = 4;
    for (int round = 0; round < max_rounds; round++) {
        if (ws->vc[0][1].count > 0) break;
        if (hex_now_sec() >= deadline) break;

        int changed = 0;

        /* Step A: AND over stone supernodes (including EDGEs? No, never through target edges).
           Only interior stone nodes m in [2, NS) chain VC(u, m, C1) + VC(m, v, C2) -> VC(u, v, C1|C2). */
        for (int m = 2; m < NS; m++) {
            if (hex_now_sec() >= deadline) break;
            /* Collect active neighbors of m in the VC graph */
            int sn_nb[VC_MAX_NODES];
            int sn_cnt = 0;
            for (int u = 0; u < N; u++) {
                if (u == m) continue;
                int lo = u < m ? u : m, hi = u < m ? m : u;
                if (ws->vc[lo][hi].count > 0) sn_nb[sn_cnt++] = u;
            }
            for (int ia = 0; ia < sn_cnt; ia++) {
                int u = sn_nb[ia];
                int lo1 = u < m ? u : m, hi1 = u < m ? m : u;
                const VCList *l1 = &ws->vc[lo1][hi1];
                int u_cell = (int)ws->node_cell[u];
                for (int ib = ia + 1; ib < sn_cnt; ib++) {
                    int v = sn_nb[ib];
                    /* Focus on stone-to-stone or stone-to-edge chains to avoid O(E^2) blowup */
                    if (!ws->is_stone[u] && !ws->is_stone[v]) continue;
                    int lo2 = v < m ? v : m, hi2 = v < m ? m : v;
                    const VCList *l2 = &ws->vc[lo2][hi2];
                    int v_cell = (int)ws->node_cell[v];
                    for (int a = 0; a < (int)l1->count; a++) {
                        Bit121 c1 = l1->carriers[a];
                        if (v_cell >= 0 && b121_test(c1, v_cell)) continue;
                        for (int b = 0; b < (int)l2->count; b++) {
                            Bit121 c2 = l2->carriers[b];
                            if (u_cell >= 0 && b121_test(c2, u_cell)) continue;
                            if (!b121_disjoint(c1, c2)) continue;
                            Bit121 uni = b121_or(c1, c2);
                            if (b121_popcount(uni) > 16) continue;
                            if (vc_add_vc(ws, u, v, uni)) changed = 1;
                        }
                    }
                }
            }
        }

        if (ws->vc[0][1].count > 0) break;

        /* Step B: AND over empty intermediate node x:
           VC(s, x, C1) + VC(x, t, C2) -> SC(s, t, C1|C2|{x}, key=x)
           Between stone supernodes (s, t) (which includes EDGE1=0 and EDGE2=1!)
           and in round 0 also stone-to-empty for 2-move edge templates. */
        for (int x = NS; x < N; x++) {
            if ((x & 7) == 0 && hex_now_sec() >= deadline) break;
            int x_cell = (int)ws->node_cell[x];

            /* Stone supernodes with VC to x */
            int st_nb[VC_MAX_NODES];
            int st_cnt = 0;
            for (int s = 0; s < NS; s++) {
                if (ws->vc[s][x].count > 0) st_nb[st_cnt++] = s;
            }
            for (int ia = 0; ia < st_cnt; ia++) {
                int s = st_nb[ia];
                const VCList *l1 = &ws->vc[s][x];
                for (int ib = ia + 1; ib < st_cnt; ib++) {
                    int t = st_nb[ib];
                    const VCList *l2 = &ws->vc[t][x];
                    for (int a = 0; a < (int)l1->count; a++) {
                        Bit121 c1 = l1->carriers[a];
                        int sz1 = b121_popcount(c1);
                        if (sz1 > 10) continue;
                        for (int b = 0; b < (int)l2->count; b++) {
                            Bit121 c2 = l2->carriers[b];
                            if (!b121_disjoint(c1, c2)) continue;
                            if (sz1 + b121_popcount(c2) > 14) continue;
                            Bit121 uni = b121_or(c1, c2);
                            b121_set(&uni, x_cell);
                            if (vc_add_sc(ws, s, t, uni, (int8_t)x_cell)) changed = 1;
                        }
                    }
                }
            }

            /* Also link EDGE1/EDGE2 through x to nearby empty cells (discovers 2-row & wing templates) */
            if (round <= 1) {
                for (int edge = 0; edge < 2; edge++) {
                    const VCList *le = &ws->vc[edge][x];
                    if (le->count == 0) continue;
                    int cnt = g_nb_cnt[x_cell];
                    for (int k = 0; k < cnt; k++) {
                        int nb = (int)g_nb[x_cell][k];
                        int v = cell_to_node[nb];
                        if (v < NS) continue;
                        for (int a = 0; a < (int)le->count; a++) {
                            Bit121 c1 = le->carriers[a];
                            if (b121_test(c1, nb) || b121_popcount(c1) > 4) continue;
                            Bit121 uni = c1;
                            b121_set(&uni, x_cell);
                            if (vc_add_sc(ws, edge, v, uni, (int8_t)x_cell)) changed = 1;
                        }
                    }
                }
            }
        }

        /* Step C: Disjoint 2-way OR rule + exact 3-way OR rule (C1 & C2 & C3 == 0) */
        for (int u = 0; u < NS; u++) {
            for (int v = u + 1; v < N; v++) {
                const VCList *sl = &ws->sc[u][v];
                if (sl->count < 2) continue;
                int max_sz = (v < NS) ? 16 : 6;
                int sc_n = (int)sl->count;
                for (int a = 0; a < sc_n; a++) {
                    Bit121 c1 = sl->carriers[a];
                    for (int b = a + 1; b < sc_n; b++) {
                        Bit121 c2 = sl->carriers[b];
                        Bit121 i12 = b121_and(c1, c2);
                        if (b121_is_zero(i12)) {
                            Bit121 uni = b121_or(c1, c2);
                            if (b121_popcount(uni) <= max_sz) {
                                if (vc_add_vc(ws, u, v, uni)) changed = 1;
                            }
                        } else if (v < NS && sc_n >= 3) {
                            /* 3-way OR: if C1 & C2 & C3 == 0, any opponent move misses at least one SC */
                            for (int d = b + 1; d < sc_n; d++) {
                                Bit121 c3 = sl->carriers[d];
                                if (b121_disjoint(i12, c3)) {
                                    Bit121 uni = b121_or(b121_or(c1, c2), c3);
                                    if (b121_popcount(uni) <= 14) {
                                        if (vc_add_vc(ws, u, v, uni)) changed = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (ws->vc[0][1].count > 0) {
            res.has_vc_win = 1;
            break;
        }
        if (!changed) break;
    }

    if (ws->vc[0][1].count > 0) {
        res.has_vc_win = 1;
    }
    const VCList *wins = &ws->sc[0][1];
    if (wins->count > 0) {
        res.has_sc_win = 1;
        res.sc_win_count = (int)wins->count;
        int best_i = 0;
        int best_sz = b121_popcount(wins->carriers[0]);
        Bit121 mp = wins->carriers[0];
        for (int i = 1; i < (int)wins->count; i++) {
            int sz = b121_popcount(wins->carriers[i]);
            if (sz < best_sz) { best_sz = sz; best_i = i; }
            mp = b121_and(mp, wins->carriers[i]);
        }
        res.win_move = (int)wins->keys[best_i];
        res.mustplay = mp;
    }
    return res;
}

#endif /* HEX_VC_H */
