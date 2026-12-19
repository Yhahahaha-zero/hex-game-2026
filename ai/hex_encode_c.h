/*
 * hex_encode_c.h - Ultra-fast bit-exact C11 Canonical Hex Feature Encoder
 *
 * Produces:
 *  - 12 planes (12x11x11-v1): bit-identical to ai/encode_v6.py (for HexNetV6)
 *  - 16 planes (16x11x11-v1): adds Two-End 0-1 BFS connectivity distance maps
 *    (self & opp), last-move hotspot, and game-progress plane (for HexNetV7).
 *
 * Canonical frame guarantees:
 *  - player == RED  -> canon[r][q] = board[r*11 + q]  (self=1 top-bottom, opp=2 left-right)
 *  - player == BLUE -> canon[q][r] = swap_rb(board[r*11 + q]) (self=1 top-bottom, opp=2 left-right)
 *  - Corners belong to both adjacent edges; exact 6 hex neighbors preserved.
 */
#ifndef HEX_ENCODE_C_H
#define HEX_ENCODE_C_H

#include <stdint.h>
#include <string.h>

#ifndef HEX_N
#define HEX_N 11
#define HEX_TOTAL 121
#define HEX_EMPTY 0
#define HEX_RED 1
#define HEX_BLUE 2
#endif

static const int8_t ENC_RING_DQ[6] = {0, 1, 1, 0, -1, -1};
static const int8_t ENC_RING_DR[6] = {-1, -1, 0, 1, 1, 0};

static const int8_t ENC_BRIDGE_SPEC[6][6] = {
    /* dq, dr, c1q, c1r, c2q, c2r */
    { 1, -2,  0, -1,  1, -1},
    { 2, -1,  1, -1,  1,  0},
    { 1,  1,  1,  0,  0,  1},
    {-1,  2,  0,  1, -1,  1},
    {-2,  1, -1,  1, -1,  0},
    {-1, -1, -1,  0,  0, -1},
};

/* Wave-propagate row bitmasks from seed rows along 6 hex neighbors */
static inline void enc_wave_rows(const uint16_t mask[HEX_N], uint16_t reach[HEX_N]) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int r = 0; r < HEX_N; r++) {
            uint16_t w = reach[r];
            if (!w) continue;
            uint16_t s = mask[r];
            uint16_t prev;
            do {
                prev = w;
                w |= (uint16_t)(((w << 1) | (w >> 1)) & s);
            } while (w != prev);
            reach[r] = w;
            if (r < HEX_N - 1) {
                uint16_t dn = (uint16_t)((w | (w >> 1)) & mask[r + 1]);
                if (dn & (uint16_t)~reach[r + 1]) {
                    reach[r + 1] |= dn;
                    changed = 1;
                }
            }
            if (r > 0) {
                uint16_t up = (uint16_t)((w | (w << 1)) & mask[r - 1]);
                if (up & (uint16_t)~reach[r - 1]) {
                    reach[r - 1] |= up;
                    changed = 1;
                }
            }
        }
    }
}

/* Wave-propagate column bitmasks (bit r in col[q]) from seed cols */
static inline void enc_wave_cols(const uint16_t mask[HEX_N], uint16_t reach[HEX_N]) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int q = 0; q < HEX_N; q++) {
            uint16_t w = reach[q];
            if (!w) continue;
            uint16_t s = mask[q];
            uint16_t prev;
            do {
                prev = w;
                w |= (uint16_t)(((w << 1) | (w >> 1)) & s);
            } while (w != prev);
            reach[q] = w;
            if (q < HEX_N - 1) {
                uint16_t rt = (uint16_t)((w | (w >> 1)) & mask[q + 1]);
                if (rt & (uint16_t)~reach[q + 1]) {
                    reach[q + 1] |= rt;
                    changed = 1;
                }
            }
            if (q > 0) {
                uint16_t lf = (uint16_t)((w | (w << 1)) & mask[q - 1]);
                if (lf & (uint16_t)~reach[q - 1]) {
                    reach[q - 1] |= lf;
                    changed = 1;
                }
            }
        }
    }
}

/* Fast 0-1 BFS (Dial's double-ended ring queue) for canonical distance from one edge */
static void enc_zero_one_bfs(const uint8_t canon[HEX_TOTAL], uint8_t color,
                             int side_mode, /* 0=top, 1=bottom, 2=left, 3=right */
                             uint8_t dist[HEX_TOTAL]) {
    memset(dist, 99, HEX_TOTAL);
    uint8_t dq[256];
    int head = 128, tail = 128;

    for (int i = 0; i < HEX_N; i++) {
        int idx;
        if (side_mode == 0) idx = i;                          /* r=0, c=i */
        else if (side_mode == 1) idx = (HEX_N - 1) * HEX_N + i; /* r=10, c=i */
        else if (side_mode == 2) idx = i * HEX_N;             /* r=i, c=0 */
        else idx = i * HEX_N + (HEX_N - 1);                   /* r=i, c=10 */

        uint8_t v = canon[idx];
        if (v == color) {
            dist[idx] = 0;
            dq[(--head) & 255] = (uint8_t)idx;
        } else if (v == HEX_EMPTY) {
            dist[idx] = 1;
            dq[(tail++) & 255] = (uint8_t)idx;
        }
    }

    while (head != tail) {
        int u = dq[(head++) & 255];
        uint8_t du = dist[u];
#ifdef HEX_PUCT_HAS_NB_TABLES
        int cnt = (int)g_nb_cnt[u];
        const uint8_t *nbs = g_nb[u];
        for (int d = 0; d < cnt; d++) {
            int nb = (int)nbs[d];
            uint8_t v = canon[nb];
            if (v != HEX_EMPTY && v != color) continue;
            uint8_t w = (v == color) ? 0 : 1;
            uint8_t nd = (uint8_t)(du + w);
            if (nd < dist[nb]) {
                dist[nb] = nd;
                if (w == 0) dq[(--head) & 255] = (uint8_t)nb;
                else dq[(tail++) & 255] = (uint8_t)nb;
            }
        }
#else
        int ur = u / HEX_N, uc = u % HEX_N;
        for (int d = 0; d < 6; d++) {
            int nr = ur + ENC_RING_DR[d];
            int nc = uc + ENC_RING_DQ[d];
            if (nr < 0 || nr >= HEX_N || nc < 0 || nc >= HEX_N) continue;
            int nb = nr * HEX_N + nc;
            uint8_t v = canon[nb];
            if (v != HEX_EMPTY && v != color) continue;
            uint8_t w = (v == color) ? 0 : 1;
            uint8_t nd = (uint8_t)(du + w);
            if (nd < dist[nb]) {
                dist[nb] = nd;
                if (w == 0) dq[(--head) & 255] = (uint8_t)nb;
                else dq[(tail++) & 255] = (uint8_t)nb;
            }
        }
#endif
    }
}

/*
 * Encode board[HEX_TOTAL] (row-major r*11+q, 0=EMPTY, 1=RED, 2=BLUE)
 * from `player`'s canonical perspective into `out[n_planes * 121]`.
 * Supports n_planes == 12 (HexNetV6) or n_planes == 16 (HexNetV7).
 */
static void hex_encode_canonical_c(const uint8_t board[HEX_TOTAL],
                                   uint8_t player,
                                   int last_idx,
                                   int n_planes,
                                   float *out) {
    memset(out, 0, (size_t)n_planes * HEX_TOTAL * sizeof(float));

    uint8_t canon[HEX_TOTAL];
    uint16_t self_row[HEX_N];
    uint16_t opp_col[HEX_N];
    memset(self_row, 0, sizeof(self_row));
    memset(opp_col, 0, sizeof(opp_col));

    int n_stones = 0;
    if (player == HEX_RED) {
        for (int r = 0; r < HEX_N; r++) {
            int base = r * HEX_N;
            for (int c = 0; c < HEX_N; c++) {
                uint8_t v = board[base + c];
                canon[base + c] = v;
                if (v == 1) {
                    out[0 * HEX_TOTAL + base + c] = 1.0f;
                    self_row[r] |= (uint16_t)(1u << c);
                    n_stones++;
                } else if (v == 2) {
                    out[1 * HEX_TOTAL + base + c] = 1.0f;
                    opp_col[c] |= (uint16_t)(1u << r);
                    n_stones++;
                } else {
                    out[2 * HEX_TOTAL + base + c] = 1.0f;
                }
            }
        }
    } else {
        /* BLUE: transpose (q, r) -> (r, q) and swap colors */
        for (int cr = 0; cr < HEX_N; cr++) {
            int base = cr * HEX_N;
            for (int cc = 0; cc < HEX_N; cc++) {
                uint8_t orig = board[cc * HEX_N + cr];
                uint8_t v = (orig == HEX_BLUE) ? 1u : ((orig == HEX_RED) ? 2u : 0u);
                canon[base + cc] = v;
                if (v == 1) {
                    out[0 * HEX_TOTAL + base + cc] = 1.0f;
                    self_row[cr] |= (uint16_t)(1u << cc);
                    n_stones++;
                } else if (v == 2) {
                    out[1 * HEX_TOTAL + base + cc] = 1.0f;
                    opp_col[cc] |= (uint16_t)(1u << cr);
                    n_stones++;
                } else {
                    out[2 * HEX_TOTAL + base + cc] = 1.0f;
                }
            }
        }
    }

    /* Planes 3 & 4: self connected to top (cr=0) & bottom (cr=10) */
    uint16_t r_top[HEX_N], r_bot[HEX_N];
    memset(r_top, 0, sizeof(r_top));
    memset(r_bot, 0, sizeof(r_bot));
    r_top[0] = self_row[0];
    r_bot[HEX_N - 1] = self_row[HEX_N - 1];
    if (r_top[0]) enc_wave_rows(self_row, r_top);
    if (r_bot[HEX_N - 1]) enc_wave_rows(self_row, r_bot);

    /* Planes 5 & 6: opp connected to left (cc=0) & right (cc=10) */
    uint16_t c_left[HEX_N], c_right[HEX_N];
    memset(c_left, 0, sizeof(c_left));
    memset(c_right, 0, sizeof(c_right));
    c_left[0] = opp_col[0];
    c_right[HEX_N - 1] = opp_col[HEX_N - 1];
    if (c_left[0]) enc_wave_cols(opp_col, c_left);
    if (c_right[HEX_N - 1]) enc_wave_cols(opp_col, c_right);

    for (int r = 0; r < HEX_N; r++) {
        int base = r * HEX_N;
        uint16_t rt = r_top[r], rb = r_bot[r];
        for (int c = 0; c < HEX_N; c++) {
            if ((rt >> c) & 1u) out[3 * HEX_TOTAL + base + c] = 1.0f;
            if ((rb >> c) & 1u) out[4 * HEX_TOTAL + base + c] = 1.0f;
            if ((c_left[c] >> r) & 1u) out[5 * HEX_TOTAL + base + c] = 1.0f;
            if ((c_right[c] >> r) & 1u) out[6 * HEX_TOTAL + base + c] = 1.0f;
        }
    }

    /* Planes 7 & 8: self & opp bridge carrier masks (stone + 2-row edge) */
    float *p7 = out + 7 * HEX_TOTAL;
    float *p8 = out + 8 * HEX_TOTAL;
    for (int r = 0; r < HEX_N; r++) {
        for (int c = 0; c < HEX_N; c++) {
            uint8_t col = canon[r * HEX_N + c];
            if (col == HEX_EMPTY) continue;
            float *dst = (col == 1) ? p7 : p8;
            for (int k = 0; k < 6; k++) {
                int tr = r + ENC_BRIDGE_SPEC[k][1];
                int tc = c + ENC_BRIDGE_SPEC[k][0];
                if (tr < 0 || tr >= HEX_N || tc < 0 || tc >= HEX_N) continue;
                if (canon[tr * HEX_N + tc] == col) {
                    int p1 = (r + ENC_BRIDGE_SPEC[k][3]) * HEX_N + (c + ENC_BRIDGE_SPEC[k][2]);
                    int p2 = (r + ENC_BRIDGE_SPEC[k][5]) * HEX_N + (c + ENC_BRIDGE_SPEC[k][4]);
                    if (canon[p1] == HEX_EMPTY && canon[p2] == HEX_EMPTY) {
                        dst[p1] = 1.0f;
                        dst[p2] = 1.0f;
                    }
                }
            }
            if (col == 1) {
                if (r == 1 && c < HEX_N - 1 && canon[c] == HEX_EMPTY && canon[c + 1] == HEX_EMPTY) {
                    dst[c] = 1.0f;
                    dst[c + 1] = 1.0f;
                } else if (r == HEX_N - 2 && c > 0 &&
                           canon[(HEX_N - 1) * HEX_N + c] == HEX_EMPTY &&
                           canon[(HEX_N - 1) * HEX_N + c - 1] == HEX_EMPTY) {
                    dst[(HEX_N - 1) * HEX_N + c] = 1.0f;
                    dst[(HEX_N - 1) * HEX_N + c - 1] = 1.0f;
                }
            } else {
                if (c == 1 && r < HEX_N - 1 &&
                    canon[r * HEX_N] == HEX_EMPTY &&
                    canon[(r + 1) * HEX_N] == HEX_EMPTY) {
                    dst[r * HEX_N] = 1.0f;
                    dst[(r + 1) * HEX_N] = 1.0f;
                } else if (c == HEX_N - 2 && r > 0 &&
                           canon[r * HEX_N + HEX_N - 1] == HEX_EMPTY &&
                           canon[(r - 1) * HEX_N + HEX_N - 1] == HEX_EMPTY) {
                    dst[r * HEX_N + HEX_N - 1] = 1.0f;
                    dst[(r - 1) * HEX_N + HEX_N - 1] = 1.0f;
                }
            }
        }
    }

    /* Plane 9: globally dead empty cells (corners excluded) */
    float *p9 = out + 9 * HEX_TOTAL;
    for (int r = 0; r < HEX_N; r++) {
        for (int c = 0; c < HEX_N; c++) {
            int idx = r * HEX_N + c;
            if (canon[idx] != HEX_EMPTY) continue;
            if ((r == 0 || r == HEX_N - 1) && (c == 0 || c == HEX_N - 1)) continue;
            uint8_t ring[6];
            for (int d = 0; d < 6; d++) {
                int nr = r + ENC_RING_DR[d], nc = c + ENC_RING_DQ[d];
                if (nr >= 0 && nr < HEX_N && nc >= 0 && nc < HEX_N) ring[d] = canon[nr * HEX_N + nc];
                else if (nr < 0 || nr >= HEX_N) ring[d] = 1;
                else ring[d] = 2;
            }
            for (int i = 0; i < 6; i++) {
                uint8_t a = ring[i];
                if (!a) continue;
                uint8_t b = ring[(i + 1) % 6];
                if (a != b) continue;
                uint8_t c2 = ring[(i + 2) % 6];
                uint8_t d2 = ring[(i + 3) % 6];
                uint8_t e2 = ring[(i + 4) % 6];
                if ((a == c2 && a == d2) ||
                    (a == c2 && e2 != 0 && e2 != a) ||
                    (d2 != 0 && d2 == e2 && d2 != a)) {
                    p9[idx] = 1.0f;
                    break;
                }
            }
        }
    }

    /* Plane 10: first-player indicator; Plane 11: row gradient */
    float *p10 = out + 10 * HEX_TOTAL;
    float *p11 = out + 11 * HEX_TOTAL;
    float first_v = (player == HEX_RED) ? 1.0f : 0.0f;
    for (int r = 0; r < HEX_N; r++) {
        float rg = (float)r / (float)(HEX_N - 1);
        int base = r * HEX_N;
        for (int c = 0; c < HEX_N; c++) {
            p10[base + c] = first_v;
            p11[base + c] = rg;
        }
    }

    if (n_planes >= 16) {
        /* Planes 12 & 13: normalized 0-1 BFS connectivity potential for self & opp */
        uint8_t d_top[HEX_TOTAL], d_bot[HEX_TOTAL], d_lft[HEX_TOTAL], d_rgt[HEX_TOTAL];
        enc_zero_one_bfs(canon, 1, 0, d_top);
        enc_zero_one_bfs(canon, 1, 1, d_bot);
        enc_zero_one_bfs(canon, 2, 2, d_lft);
        enc_zero_one_bfs(canon, 2, 3, d_rgt);

        float *p12 = out + 12 * HEX_TOTAL;
        float *p13 = out + 13 * HEX_TOTAL;
        float *p14 = out + 14 * HEX_TOTAL;
        float *p15 = out + 15 * HEX_TOTAL;
        float prog = (float)n_stones / (float)HEX_TOTAL;

        for (int i = 0; i < HEX_TOTAL; i++) {
            uint8_t v = canon[i];
            if (v != 2 && d_top[i] < 50 && d_bot[i] < 50) {
                int s = (int)d_top[i] + (int)d_bot[i] - (v == HEX_EMPTY ? 1 : 0);
                if (s < 0) s = 0;
                p12[i] = 1.0f / (1.0f + 0.25f * (float)s);
            }
            if (v != 1 && d_lft[i] < 50 && d_rgt[i] < 50) {
                int s = (int)d_lft[i] + (int)d_rgt[i] - (v == HEX_EMPTY ? 1 : 0);
                if (s < 0) s = 0;
                p13[i] = 1.0f / (1.0f + 0.25f * (float)s);
            }
            p15[i] = prog;
        }
        if (last_idx >= 0 && last_idx < HEX_TOTAL) {
            int lr = last_idx / HEX_N, lq = last_idx % HEX_N;
            int cidx = (player == HEX_RED) ? last_idx : (lq * HEX_N + lr);
            p14[cidx] = 1.0f;
        }
    }
}

#endif /* HEX_ENCODE_C_H */
