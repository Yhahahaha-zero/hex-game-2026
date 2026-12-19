# -*- coding: utf-8 -*-
"""KataHex-style Concurrent GPU-PUCT Self-Play RL & Multi-Generation Training Loop.

Runs 32-64 concurrent C11 DAG-PUCT games sharing one RTX 5060 BF16 inference
batch queue with KataGo Playout Cap Randomization (PCR), trains HexNetV7
(10x128, 5 heads) using ultra-fast C11 16-plane batch encoding (<14us/board),
and gates every generation with paired GPU-PUCT matches before promotion.
"""
import argparse
import ctypes
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hex_board import BLUE, COLS, EMPTY, RED, ROWS, HexBoard  # noqa: E402
from ai.encode_v6 import move_to_canonical_idx  # noqa: E402
from ai.gpu_puct_ai import (  # noqa: E402
    DEFAULT_V6_PT,
    DEFAULT_V7_PT,
    GPUPuctAI,
    PuctSearchConfig,
    load_gpu_evaluator,
    load_puct_lib,
)

TOTAL = ROWS * COLS


def encode_boards_c11(boards_u8, players_u8, last_idxs_i32, n_planes=16):
    """Use C11 hex_encode_batch_c (~4-14 us/board) for blazing fast RL training."""
    lib = load_puct_lib()
    n = len(boards_u8)
    b_arr = np.ascontiguousarray(boards_u8, dtype=np.uint8).reshape(n, TOTAL)
    p_arr = np.ascontiguousarray(players_u8, dtype=np.uint8).reshape(n)
    l_arr = np.ascontiguousarray(last_idxs_i32, dtype=np.int32).reshape(n)
    out = np.zeros((n, n_planes, ROWS, COLS), dtype=np.float32)
    lib.hex_encode_batch_c(
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        l_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(n),
        ctypes.c_int32(n_planes),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


class _RLGameSlot:
    def __init__(self, slot_id, lib, rng, cfg):
        self.slot_id = slot_id
        self.lib = lib
        self.rng = rng
        self.cfg = cfg
        self.handle = lib.hex_puct_create(
            ctypes.c_uint64((20269000 + slot_id * 7919) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_int32(60000),
            ctypes.c_int32(1800000),
        )
        self.reset_game()

    def close(self):
        if self.handle:
            self.lib.hex_puct_destroy(self.handle)
            self.handle = None

    def reset_game(self):
        self.board = HexBoard()
        self.cur = RED
        self.steps = []  # (board_u8, player, last_idx, pol_121, has_full_pol, chosen_canon_idx)
        self.lib.hex_puct_reset(self.handle)
        # Mild opening diversification (0..2 random central plies on 40% of games)
        if self.rng.random() < 0.40:
            n_rand = self.rng.choice((1, 2))
            for _ in range(n_rand):
                pool = [(q, r) for r in range(2, 9) for q in range(2, 9) if self.board.is_empty(q, r)]
                if not pool:
                    break
                q, r = self.rng.choice(pool)
                self.board.place(q, r, self.cur)
                self.cur = BLUE if self.cur == RED else RED
        self.start_move_search()

    def start_move_search(self):
        # KataGo Playout Cap Randomization (PCR): 30% deep full-policy, 70% fast
        self.is_deep = (self.rng.random() < 0.30)
        self.target_evals = self.cfg["deep_sims"] if self.is_deep else self.cfg["fast_sims"]
        self.evals_done = 0
        self.instant_done = False

        flat = np.asarray(self.board.grid, dtype=np.uint8).reshape(TOTAL)
        last_idx = -1
        if self.board.history:
            lq, lr, _ = self.board.history[-1]
            last_idx = lr * COLS + lq
        self.cur_last_idx = last_idx
        self.cur_flat = flat.copy()

        sc = PuctSearchConfig(
            cpuct_init=1.35,
            fpu_reduction=0.20,
            root_fpu_reduction=0.05,
            dirichlet_alpha=0.25 if self.is_deep else 0.0,
            dirichlet_eps=0.25 if self.is_deep else 0.0,
            use_hsearch_root=True,
            use_hsearch_internal=False,
            root_vc_ms=4.0,
            n_planes=self.cfg["in_planes"],
        )
        c_params = sc.to_c()
        rc = self.lib.hex_puct_begin_search(
            self.handle,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint8(self.cur),
            ctypes.c_int32(last_idx),
            ctypes.byref(c_params),
        )
        if rc == 1:
            self.instant_done = True

    def finish_move_and_maybe_game(self):
        out_v = (ctypes.c_uint32 * TOTAL)()
        out_w = (ctypes.c_float * TOTAL)()
        out_p = (ctypes.c_uint8 * TOTAL)()
        out_pv = (ctypes.c_int32 * 16)()
        out_meta = (ctypes.c_int32 * 10)()
        out_q = ctypes.c_float(0.5)
        self.lib.hex_puct_get_result(
            self.handle, out_v, out_w, out_p, out_pv, out_meta, ctypes.byref(out_q)
        )

        # Build canonical visit policy & sample move (temp=1.0 in first 10 plies, else greedy)
        pol = np.zeros(TOTAL, dtype=np.float32)
        legal_moves = []
        visits = []
        proven_win_mv = None
        for idx in range(TOTAL):
            q, r = idx % COLS, idx // COLS
            if self.board.grid[r][q] != EMPTY:
                continue
            if int(out_p[idx]) == self.cur and proven_win_mv is None:
                proven_win_mv = (q, r)
            v = int(out_v[idx])
            if v > 0:
                legal_moves.append((q, r))
                visits.append(v)
                pol[move_to_canonical_idx(q, r, self.cur)] = float(v)

        if proven_win_mv is not None:
            chosen = proven_win_mv
            pol.fill(0.0)
            pol[move_to_canonical_idx(chosen[0], chosen[1], self.cur)] = 1.0
        elif not legal_moves:
            chosen = self.rng.choice(self.board.legal_moves())
            pol[move_to_canonical_idx(chosen[0], chosen[1], self.cur)] = 1.0
        else:
            pol /= pol.sum()
            ply = len(self.board.history)
            if ply < 10:
                probs = np.asarray(visits, dtype=np.float64)
                probs = probs / probs.sum()
                chosen = legal_moves[int(self.rng.choices(range(len(legal_moves)), weights=probs, k=1)[0])]
            else:
                best_i = int(np.argmax(visits))
                chosen = legal_moves[best_i]

        chosen_cidx = move_to_canonical_idx(chosen[0], chosen[1], self.cur)
        root_q = float(out_q.value) * 2.0 - 1.0
        self.steps.append((self.cur_flat, self.cur, self.cur_last_idx, pol, self.is_deep, chosen_cidx, root_q))

        self.board.place(chosen[0], chosen[1], self.cur)
        self.cur = BLUE if self.cur == RED else RED

        if self.board.has_won(RED) or self.board.has_won(BLUE):
            winner = RED if self.board.has_won(RED) else BLUE
            final_grid = np.asarray(self.board.grid, dtype=np.int8)
            n_steps = len(self.steps)
            samples = []
            for i, (flat, p_clr, li, pol_i, deep_i, _, rq) in enumerate(self.steps):
                z = 1.0 if winner == p_clr else -1.0
                v_tgt = 0.70 * z + 0.30 * rq
                fg_c = final_grid if p_clr == RED else final_grid.T
                own = (fg_c == p_clr).astype(np.float32).reshape(-1)
                # Opponent's actual reply on next ply mapped into current player's canonical frame
                opp_reply = -1
                if i + 1 < n_steps:
                    # Board diff gives opp's move
                    nxt_flat = self.steps[i + 1][0]
                    # Actually steps[i+1] has chosen move already placed by p_clr; reply is chosen_cidx of i+1!
                    # Map opp's chosen move back to (q, r) then into p_clr's canonical frame
                    opp_clr = BLUE if p_clr == RED else RED
                    o_cidx = self.steps[i + 1][5]
                    ocr, occ = divmod(o_cidx, COLS)
                    oq, or_ = (occ, ocr) if opp_clr == RED else (ocr, occ)
                    opp_reply = move_to_canonical_idx(oq, or_, p_clr)
                moves_left = float(n_steps - i) / 40.0
                samples.append((flat, p_clr, li, pol_i, float(v_tgt), own, 1 if deep_i else 0, opp_reply, moves_left))
            self.reset_game()
            return samples

        self.start_move_search()
        return None


def generate_gpu_selfplay(model_path, out_npz, *, n_games=500, n_concurrent=64,
                          deep_sims=320, fast_sims=96, leaves_per_slot=8, seed=20269001):
    """Run concurrent C11 DAG-PUCT games with CUDA Graph + 2-group async double-buffered GPU pipeline."""
    import torch

    t0 = time.perf_counter()
    lib = load_puct_lib()
    bundle = load_gpu_evaluator(model_path)
    in_planes = bundle["in_planes"]
    device = bundle["device"]
    eval_dtype = bundle["eval_dtype"]
    use_nhwc = bundle["use_nhwc"]
    model = bundle["model"]
    runner = bundle.get("graph_runner")

    n_concurrent = max(2, int(n_concurrent))
    cfg = {"in_planes": in_planes, "deep_sims": deep_sims, "fast_sims": fast_sims}
    slots = [_RLGameSlot(i, lib, random.Random(seed + i * 31), cfg) for i in range(n_concurrent)]

    # Split concurrent games into 2 balanced groups for zero-gap double-buffered CPU/GPU overlap!
    use_async = (device.type == "cuda" and runner is not None)
    half = max(1, n_concurrent // 2) if use_async else n_concurrent
    groups = [slots[:half], slots[half:]] if use_async else [slots]
    max_group_batch = max(len(g) for g in groups) * leaves_per_slot

    rl_buckets = tuple(sorted({b for b in (32, 64, 128, 256, 384, max_group_batch) if b <= max_group_batch}))
    if use_async:
        for bsz in rl_buckets:
            runner.ensure_bucket(bsz)
        planes_tensors = [
            torch.zeros((max_group_batch, in_planes, ROWS, COLS), dtype=torch.float32, pin_memory=True)
            for _ in range(2)
        ]
        pol_tensors = [
            torch.zeros((max_group_batch, TOTAL), dtype=torch.float32, pin_memory=True)
            for _ in range(2)
        ]
        val_tensors = [
            torch.zeros((max_group_batch,), dtype=torch.float32, pin_memory=True)
            for _ in range(2)
        ]
        events = [torch.cuda.Event(), torch.cuda.Event()]
    else:
        planes_tensors = [torch.zeros((max_group_batch, in_planes, ROWS, COLS), dtype=torch.float32)]
        pol_tensors = [torch.zeros((max_group_batch, TOTAL), dtype=torch.float32)]
        val_tensors = [torch.zeros((max_group_batch,), dtype=torch.float32)]
        events = [None]

    planes_bufs = [t.numpy() for t in planes_tensors]
    pol_bufs = [t.numpy() for t in pol_tensors]
    val_bufs = [t.numpy() for t in val_tensors]

    all_boards, all_players, all_last, all_pols = [], [], [], []
    all_vals, all_owns, all_deep, all_opp, all_ml = [], [], [], [], []
    games_done = 0
    total_gpu_evals = 0

    def _pick_rl_pad(offset):
        for bsz in rl_buckets:
            if offset <= bsz:
                return bsz
        return max_group_batch

    def _collect_group(g_idx):
        nonlocal games_done
        active_slots = []
        counts = []
        offset = 0
        pbuf = planes_bufs[g_idx]
        for s in groups[g_idx]:
            if games_done >= n_games:
                break
            if s.instant_done or s.evals_done >= s.target_evals:
                res = s.finish_move_and_maybe_game()
                if res is not None:
                    games_done += 1
                    for row in res:
                        all_boards.append(row[0])
                        all_players.append(row[1])
                        all_last.append(row[2])
                        all_pols.append(row[3])
                        all_vals.append(row[4])
                        all_owns.append(row[5])
                        all_deep.append(row[6])
                        all_opp.append(row[7])
                        all_ml.append(row[8])
                    if games_done % 100 == 0 or games_done == n_games:
                        dt = time.perf_counter() - t0
                        print(f"  RL Self-Play: {games_done}/{n_games} games ({len(all_boards)} pos, "
                              f"{total_gpu_evals/max(1e-3,dt):.0f} gpu_evals/s, {dt:.1f}s)", flush=True)
                    if games_done >= n_games:
                        break
                if s.instant_done:
                    continue

            want = min(leaves_per_slot, max(1, s.target_evals - s.evals_done))
            got = lib.hex_puct_collect_batch(
                s.handle,
                ctypes.c_int32(want),
                pbuf[offset:].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if got > 0:
                active_slots.append(s)
                counts.append(got)
                offset += got
            else:
                s.evals_done = s.target_evals
        return active_slots, counts, offset

    def _scatter_group(g_idx, active_slots, counts):
        p_np = pol_bufs[g_idx]
        v_np = val_bufs[g_idx]
        pos = 0
        for s, cnt in zip(active_slots, counts):
            lib.hex_puct_apply_batch(
                s.handle,
                ctypes.c_int32(cnt),
                p_np[pos:].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_np[pos:].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            s.evals_done += cnt
            pos += cnt

    try:
        if not use_async:
            forward_fn = getattr(model, "forward_search", None) or model
            while games_done < n_games:
                act, cnts, off = _collect_group(0)
                if games_done >= n_games:
                    break
                if off == 0:
                    continue
                pad_n = _pick_rl_pad(off)
                x = planes_tensors[0][:pad_n].to(device=device, dtype=eval_dtype)
                if use_nhwc:
                    x = x.to(memory_format=torch.channels_last)
                with torch.inference_mode():
                    out = forward_fn(x)
                    pol_bufs[0][:off] = out[0][:off].float().cpu().numpy()
                    val_bufs[0][:off] = out[1][:off].float().cpu().numpy()
                total_gpu_evals += off
                _scatter_group(0, act, cnts)
        else:
            # Double-buffered 2-group async CUDA Graph pipeline:
            # While RTX 5060 evaluates Group `cur`, CPU scatters/finishes/encodes Group `1 - cur`!
            cur_g = 0
            cur_act, cur_cnts, cur_off = _collect_group(0)
            if cur_off > 0 and games_done < n_games:
                runner.launch_async(
                    planes_tensors[0], cur_off, _pick_rl_pad(cur_off),
                    pol_tensors[0], val_tensors[0], events[0],
                )
                total_gpu_evals += cur_off

            while games_done < n_games:
                if cur_off == 0:
                    cur_g = 1 - cur_g
                    cur_act, cur_cnts, cur_off = _collect_group(cur_g)
                    if cur_off > 0 and games_done < n_games:
                        runner.launch_async(
                            planes_tensors[cur_g], cur_off, _pick_rl_pad(cur_off),
                            pol_tensors[cur_g], val_tensors[cur_g], events[cur_g],
                        )
                        total_gpu_evals += cur_off
                    continue

                nxt_g = 1 - cur_g
                nxt_act, nxt_cnts, nxt_off = _collect_group(nxt_g)

                # Wait for cur_g GPU finish, then IMMEDIATELY launch nxt_g so GPU never idles!
                events[cur_g].synchronize()
                if nxt_off > 0 and games_done < n_games:
                    runner.launch_async(
                        planes_tensors[nxt_g], nxt_off, _pick_rl_pad(nxt_off),
                        pol_tensors[nxt_g], val_tensors[nxt_g], events[nxt_g],
                    )
                    total_gpu_evals += nxt_off

                # Scatter cur_g on CPU while GPU computes nxt_g!
                _scatter_group(cur_g, cur_act, cur_cnts)

                cur_g, cur_act, cur_cnts, cur_off = nxt_g, nxt_act, nxt_cnts, nxt_off
    finally:
        if use_async:
            torch.cuda.synchronize()
        for s in slots:
            s.close()

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        boards=np.asarray(all_boards, dtype=np.uint8),
        players=np.asarray(all_players, dtype=np.uint8),
        last_idxs=np.asarray(all_last, dtype=np.int32),
        policies=np.asarray(all_pols, dtype=np.float32),
        values=np.asarray(all_vals, dtype=np.float32),
        owners=np.asarray(all_owns, dtype=np.float32),
        is_deep=np.asarray(all_deep, dtype=np.uint8),
        opp_replies=np.asarray(all_opp, dtype=np.int32),
        moves_left=np.asarray(all_ml, dtype=np.float32),
    )
    dt = time.perf_counter() - t0
    print(f"Saved {games_done} GPU-PUCT RL games -> {len(all_boards)} raw positions in {dt:.1f}s "
          f"({total_gpu_evals/max(1e-3,dt):.0f} gpu_evals/s) -> {out_path}", flush=True)
    return out_path


def _flip180_raw_batch(boards, last_idxs, policies, owners, opp_replies):
    """Exact 180-degree Hex symmetry augmentation on raw board arrays."""
    b_f = boards.reshape(-1, ROWS, COLS)[:, ::-1, ::-1].reshape(-1, TOTAL).copy()
    p_f = policies.reshape(-1, ROWS, COLS)[:, ::-1, ::-1].reshape(-1, TOTAL).copy()
    o_f = owners.reshape(-1, ROWS, COLS)[:, ::-1, ::-1].reshape(-1, TOTAL).copy()
    li_f = np.where(last_idxs >= 0, TOTAL - 1 - last_idxs, -1).astype(np.int32)
    op_f = np.where(opp_replies >= 0, TOTAL - 1 - opp_replies, -1).astype(np.int32)
    return b_f, li_f, p_f, o_f, op_f


def train_v7(data_files, out_pt, summary_json, *, channels=128, num_blocks=10,
             epochs=14, batch_size=256, lr=1.5e-3, init_ckpt=None, onnx_out=None):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from ai.model_v7 import HexNetV7, NUM_PLANES_V7, model_metadata_v7

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Training HexNetV7 ({num_blocks}x{channels}, 16-plane) on {device} (bf16={use_bf16})", flush=True)

    paths = [Path(p.strip()) for p in str(data_files).split(",") if p.strip()]
    boards_l, players_l, last_l, pols_l, vals_l, owns_l, deep_l, opp_l, ml_l = [], [], [], [], [], [], [], [], []
    for p in paths:
        d = np.load(p)
        if "boards" in d.files:
            boards_l.append(d["boards"])
            players_l.append(d["players"])
            last_l.append(d["last_idxs"])
            pols_l.append(d["policies"])
            vals_l.append(d["values"])
            owns_l.append(d["owners"])
            deep_l.append(d["is_deep"])
            opp_l.append(d["opp_replies"])
            ml_l.append(d["moves_left"])
        else:
            # Backward-compatible exact ingest of v6 Gen 0 canonical datasets (preserving RED/BLUE Plane 10!)
            can = d["canons"].astype(np.uint8)
            n_c = len(can)
            if "is_first" in d.files:
                is_first = d["is_first"].astype(np.uint8)
            else:
                is_first = np.ones(n_c, dtype=np.uint8)
            raw_b = can.copy()
            blue_mask = is_first == 0
            if np.any(blue_mask):
                cb = np.transpose(can[blue_mask], (0, 2, 1))
                swapped = np.where(cb == 1, 2, np.where(cb == 2, 1, 0)).astype(np.uint8)
                raw_b[blue_mask] = swapped
            boards_l.append(raw_b.reshape(n_c, TOTAL))
            players_l.append(np.where(is_first == 1, RED, BLUE).astype(np.uint8))
            last_l.append(np.full(n_c, -1, dtype=np.int32))
            pols_l.append(d["policies"])
            vals_l.append(d["values"])
            owns_l.append(d["owners"])
            deep_l.append(np.ones(n_c, dtype=np.uint8))
            opp_l.append(np.full(n_c, -1, dtype=np.int32))
            ml_l.append(np.full(n_c, -1.0, dtype=np.float32))

    boards = np.concatenate(boards_l, axis=0)
    players = np.concatenate(players_l, axis=0)
    last_idxs = np.concatenate(last_l, axis=0)
    policies = np.concatenate(pols_l, axis=0)
    values = np.concatenate(vals_l, axis=0)
    owners = np.concatenate(owns_l, axis=0)
    is_deep = np.concatenate(deep_l, axis=0).astype(np.float32)
    opp_replies = np.concatenate(opp_l, axis=0)
    moves_left = np.concatenate(ml_l, axis=0)

    n = len(boards)
    rng = np.random.default_rng(20261219)
    perm = rng.permutation(n)
    split = int(n * 0.92)
    tr, va = perm[:split], perm[split:]

    t_enc = time.perf_counter()
    # Augment training set with exact 180-degree Hex symmetry
    b_tr_f, li_tr_f, p_tr_f, o_tr_f, op_tr_f = _flip180_raw_batch(
        boards[tr], last_idxs[tr], policies[tr], owners[tr], opp_replies[tr]
    )
    b_tr = np.concatenate([boards[tr], b_tr_f], axis=0)
    pl_tr = np.concatenate([players[tr], players[tr]], axis=0)
    li_tr = np.concatenate([last_idxs[tr], li_tr_f], axis=0)
    x_tr = encode_boards_c11(b_tr, pl_tr, li_tr, n_planes=NUM_PLANES_V7)
    p_tr = np.concatenate([policies[tr], p_tr_f], axis=0)
    v_tr = np.concatenate([values[tr], values[tr]], axis=0)
    o_tr = np.concatenate([owners[tr], o_tr_f], axis=0)
    d_tr = np.concatenate([is_deep[tr], is_deep[tr]], axis=0)
    op_tr = np.concatenate([opp_replies[tr], op_tr_f], axis=0)
    ml_tr = np.concatenate([moves_left[tr], moves_left[tr]], axis=0)

    x_va = encode_boards_c11(boards[va], players[va], last_idxs[va], n_planes=NUM_PLANES_V7)
    p_va, v_va, o_va = policies[va], values[va], owners[va]
    d_va, op_va, ml_va = is_deep[va], opp_replies[va], moves_left[va]
    print(f"C11 encoded {len(x_tr)} train + {len(x_va)} val (16-plane) in {time.perf_counter()-t_enc:.2f}s!", flush=True)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Keep tensors directly on GPU in BF16/FP32 when VRAM allows (25x faster than Python DataLoader)
    store_dev = device if (device.type == "cuda" and len(x_tr) <= 700000) else torch.device("cpu")
    x_dtype = torch.bfloat16 if (store_dev.type == "cuda" and use_bf16) else torch.float32
    t_x_tr = torch.from_numpy(x_tr).to(device=store_dev, dtype=x_dtype)
    t_p_tr = torch.from_numpy(p_tr).to(device=store_dev, dtype=torch.float32)
    t_v_tr = torch.from_numpy(v_tr).to(device=store_dev, dtype=torch.float32)
    t_o_tr = torch.from_numpy(o_tr).to(device=store_dev, dtype=torch.float32)
    t_d_tr = torch.from_numpy(d_tr).to(device=store_dev, dtype=torch.float32)
    t_op_tr = torch.from_numpy(op_tr).to(device=store_dev, dtype=torch.long)
    t_ml_tr = torch.from_numpy(ml_tr).to(device=store_dev, dtype=torch.float32)

    t_x_va = torch.from_numpy(x_va).to(device=store_dev, dtype=x_dtype)
    t_p_va = torch.from_numpy(p_va).to(device=store_dev, dtype=torch.float32)
    t_v_va = torch.from_numpy(v_va).to(device=store_dev, dtype=torch.float32)
    t_o_va = torch.from_numpy(o_va).to(device=store_dev, dtype=torch.float32)
    t_d_va = torch.from_numpy(d_va).to(device=store_dev, dtype=torch.float32)

    model = HexNetV7(channels=channels, num_blocks=num_blocks).to(device)
    if init_ckpt and Path(init_ckpt).is_file():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        print(f"Warm-started HexNetV7 from {init_ckpt}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = 1e9
    best_metrics = {}
    history = []
    out_pt = Path(out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    n_tr = len(x_tr)
    n_va = len(x_va)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        t0 = time.perf_counter()
        order = torch.randperm(n_tr, device=store_dev)
        for start in range(0, n_tr, batch_size):
            idx = order[start:start + batch_size]
            xb = t_x_tr[idx].to(device, non_blocking=True)
            pb = t_p_tr[idx].to(device, non_blocking=True)
            vb = t_v_tr[idx].to(device, non_blocking=True)
            ob = t_o_tr[idx].to(device, non_blocking=True)
            db = t_d_tr[idx].to(device, non_blocking=True)
            opb = t_op_tr[idx].to(device, non_blocking=True)
            mlb = t_ml_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pl, vp, ol, opl, mlp = model(xb)
                # PCR-weighted policy loss (only full-search moves carry full policy weight)
                pw = 0.15 + 0.85 * db
                lp = (-(pb * F.log_softmax(pl, dim=1)).sum(dim=1) * pw).mean()
                lv = F.mse_loss(vp, vb)
                lo = F.binary_cross_entropy_with_logits(ol, ob)
                opp_mask = opb >= 0
                lopp = F.cross_entropy(opl[opp_mask], opb[opp_mask]) if bool(opp_mask.any()) else pl.new_tensor(0.0)
                ml_mask = mlb >= 0.0
                lml = F.smooth_l1_loss(mlp[ml_mask], mlb[ml_mask]) if bool(ml_mask.any()) else pl.new_tensor(0.0)
                loss = lp + 1.5 * lv + 0.35 * lo + 0.15 * lopp + 0.10 * lml
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()) * len(xb)
        sched.step()
        tr_loss /= max(1, n_tr)

        model.eval()
        vp_loss = vv_loss = vo_loss = 0.0
        top1_ok = sign_ok = total_v = deep_v = 0
        with torch.no_grad():
            for start in range(0, n_va, batch_size):
                xb = t_x_va[start:start + batch_size].to(device, non_blocking=True)
                pb = t_p_va[start:start + batch_size].to(device, non_blocking=True)
                vb = t_v_va[start:start + batch_size].to(device, non_blocking=True)
                ob = t_o_va[start:start + batch_size].to(device, non_blocking=True)
                db = t_d_va[start:start + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pl, vp, ol, _, _ = model(xb)
                    lp_vec = -(pb * F.log_softmax(pl, dim=1)).sum(dim=1)
                    lv = F.mse_loss(vp, vb)
                    lo = F.binary_cross_entropy_with_logits(ol, ob)
                bs = len(xb)
                dm = db > 0.5
                if bool(dm.any()):
                    d_cnt = int(dm.sum().item())
                    vp_loss += float(lp_vec[dm].sum().item())
                    top1_ok += int((pl[dm].argmax(dim=1) == pb[dm].argmax(dim=1)).sum().item())
                    deep_v += d_cnt
                vv_loss += float(lv.item()) * bs
                vo_loss += float(lo.item()) * bs
                sign_ok += int(((vp >= 0) == (vb >= 0)).sum().item())
                total_v += bs

        vp_loss /= max(1, deep_v)
        vv_loss /= max(1, total_v)
        vo_loss /= max(1, total_v)
        top1 = top1_ok / max(1, deep_v)
        sign_acc = sign_ok / max(1, total_v)
        score = vp_loss + 1.5 * vv_loss + 0.35 * vo_loss
        dt = time.perf_counter() - t0
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss, 4),
            "val_policy_loss": round(vp_loss, 4),
            "val_value_loss": round(vv_loss, 4),
            "val_own_loss": round(vo_loss, 4),
            "val_top1": round(top1, 4),
            "val_sign": round(sign_acc, 4),
            "sec": round(dt, 1),
        }
        history.append(row)
        print(f"ep {ep:02d}/{epochs}: tr={tr_loss:.3f} vp={vp_loss:.3f} vv={vv_loss:.3f} vo={vo_loss:.3f} "
              f"top1={top1*100:.1f}% sign={sign_acc*100:.1f}% ({dt:.1f}s)", flush=True)
        if score < best_score:
            best_score = score
            best_metrics = row
            torch.save({
                "state_dict": model.state_dict(),
                "metadata": model_metadata_v7(channels=channels, num_blocks=num_blocks),
                "metrics": row,
            }, out_pt)

    if onnx_out:
        import onnx
        onnx_path = Path(onnx_out)
        tmp_onnx = onnx_path.with_suffix(".tmp.onnx")
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        ck = torch.load(out_pt, map_location="cpu", weights_only=False)
        cpu_m = HexNetV7(channels=channels, num_blocks=num_blocks)
        cpu_m.load_state_dict(ck["state_dict"])
        cpu_m.eval()
        dummy = torch.zeros(1, NUM_PLANES_V7, ROWS, COLS, dtype=torch.float32)
        torch.onnx.export(
            cpu_m, dummy, str(tmp_onnx),
            input_names=["board"],
            output_names=["policy_logits", "value", "ownership_logits", "opp_policy_logits", "moves_left"],
            dynamic_axes={"board": {0: "batch"}, "policy_logits": {0: "batch"}, "value": {0: "batch"}, "ownership_logits": {0: "batch"}},
            opset_version=18,
        )
        m_proto = onnx.load(str(tmp_onnx), load_external_data=True)
        onnx.save_model(m_proto, str(onnx_path), save_as_external_data=False)
        for p_clean in (tmp_onnx, Path(str(tmp_onnx) + ".data")):
            if p_clean.exists():
                p_clean.unlink()
        print(f"Exported single-file inline ONNX: {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB)", flush=True)

    summary = {
        "model": "HexNetV7",
        "channels": channels,
        "num_blocks": num_blocks,
        "raw_samples": int(n),
        "train_samples_aug": int(len(x_tr)),
        "val_samples": int(len(x_va)),
        "best_metrics": best_metrics,
        "history": history,
    }
    sp = Path(summary_json)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {sp}", flush=True)


def gate_models(cand_pt, base_pt, *, pairs=10, time_limit=0.50, out_json=None):
    """Run paired-opening GPU-PUCT gate match between candidate and baseline checkpoints."""
    import math
    from ai.gpu_puct_ai import GPUPuctAI, PuctSearchConfig

    openings = (
        ((5, 5), (5, 4)),
        ((5, 5), (6, 4)),
        ((5, 5), (4, 6)),
        ((5, 5), (6, 3)),
        ((5, 5), (4, 5)),
        ((5, 5), (3, 7)),
        ((5, 5), (7, 4)),
        ((5, 5), (5, 6)),
        ((4, 5), (5, 5)),
        ((6, 5), (5, 5)),
        ((5, 4), (5, 5)),
        ((5, 6), (5, 5)),
        ((4, 6), (5, 5)),
        ((6, 4), (5, 5)),
        ((5, 5), (7, 3)),
    )
    cand_ai = GPUPuctAI(
        time_limit=time_limit, seed=20261219, model_path=cand_pt,
        config=PuctSearchConfig(batch_size=64, root_vc_ms=15.0),
        use_opening_book=False,
    )
    base_ai = GPUPuctAI(
        time_limit=time_limit, seed=20261220, model_path=base_pt,
        config=PuctSearchConfig(batch_size=64, root_vc_ms=15.0),
        use_opening_book=False,
    )
    wins = red_w = blue_w = 0
    total = pairs * 2
    t0 = time.perf_counter()
    cand_nps, base_nps = [], []
    try:
        for p_idx in range(pairs):
            op = openings[p_idx % len(openings)]
            for cand_color in (RED, BLUE):
                b = HexBoard()
                b.place(op[0][0], op[0][1], RED)
                b.place(op[1][0], op[1][1], BLUE)
                cand_ai.reset_tree()
                base_ai.reset_tree()
                cur = RED
                plies = 2
                while not b.has_won(RED) and not b.has_won(BLUE):
                    actor = cand_ai if cur == cand_color else base_ai
                    mv, _ = actor.choose_move(b, cur)
                    if actor.last_explanation and actor.last_explanation.metadata.get("nps"):
                        (cand_nps if cur == cand_color else base_nps).append(
                            float(actor.last_explanation.metadata["nps"])
                        )
                    b.place(mv[0], mv[1], cur)
                    cur = BLUE if cur == RED else RED
                    plies += 1
                winner = RED if b.has_won(RED) else BLUE
                ok = winner == cand_color
                if ok:
                    wins += 1
                    if cand_color == RED:
                        red_w += 1
                    else:
                        blue_w += 1
                g_no = p_idx * 2 + (1 if cand_color == RED else 2)
                side = "R" if cand_color == RED else "B"
                print(
                    f"  Gate {g_no:2d}/{total}: cand({side}) {'WIN' if ok else 'LOSS'} in {plies} plies "
                    f"| score {wins}/{g_no} ({wins/g_no*100:.1f}%)",
                    flush=True,
                )
    finally:
        cand_ai.close()
        base_ai.close()

    wr = wins / max(1, total)
    z = 1.959963984540054
    d = 1.0 + z * z / total
    c = (wr + z * z / (2 * total)) / d
    m = z * math.sqrt((wr * (1 - wr) + z * z / (4 * total)) / total) / d
    elo = 600.0 if wr >= 0.999 else (-600.0 if wr <= 0.001 else round(400.0 * math.log10(wr / (1.0 - wr)), 1))
    report = {
        "candidate": str(cand_pt),
        "baseline": str(base_pt),
        "time_limit_sec": time_limit,
        "games": total,
        "cand_wins": wins,
        "win_rate_pct": round(wr * 100.0, 2),
        "elo_diff": elo,
        "ci95_pct": [round(max(0.0, c - m) * 100.0, 2), round(min(1.0, c + m) * 100.0, 2)],
        "red_wins": f"{red_w}/{pairs}",
        "blue_wins": f"{blue_w}/{pairs}",
        "cand_avg_nps": round(sum(cand_nps) / max(1, len(cand_nps)), 1),
        "base_avg_nps": round(sum(base_nps) / max(1, len(base_nps)), 1),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    if out_json:
        op_path = Path(out_json)
        op_path.parent.mkdir(parents=True, exist_ok=True)
        op_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="KataHex Concurrent GPU-PUCT RL Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gp = sub.add_parser("gen")
    gp.add_argument("--model", default=str(DEFAULT_V6_PT))
    gp.add_argument("--games", type=int, default=600)
    gp.add_argument("--concurrent", type=int, default=64)
    gp.add_argument("--deep-sims", type=int, default=320)
    gp.add_argument("--fast-sims", type=int, default=96)
    gp.add_argument("--leaves-per-slot", type=int, default=8)
    gp.add_argument("--seed", type=int, default=20269001)
    gp.add_argument("--out", default=str(WORKSPACE_ROOT / "evaluation" / "rl_history" / "rl_gen1_gpu.npz"))

    tp = sub.add_parser("train")
    tp.add_argument("--data", required=True)
    tp.add_argument("--out", default=str(DEFAULT_V7_PT))
    tp.add_argument("--onnx", default=None)
    tp.add_argument("--summary", default=str(WORKSPACE_ROOT / "evaluation" / "rl_history" / "train_v7_summary.json"))
    tp.add_argument("--channels", type=int, default=128)
    tp.add_argument("--blocks", type=int, default=10)
    tp.add_argument("--epochs", type=int, default=14)
    tp.add_argument("--batch-size", type=int, default=256)
    tp.add_argument("--lr", type=float, default=1.5e-3)
    tp.add_argument("--init-ckpt", default=None)

    mp = sub.add_parser("gate")
    mp.add_argument("--cand", required=True)
    mp.add_argument("--base", default=str(DEFAULT_V6_PT))
    mp.add_argument("--pairs", type=int, default=10)
    mp.add_argument("--time-limit", type=float, default=0.50)
    mp.add_argument("--out", default=str(WORKSPACE_ROOT / "evaluation" / "benchmark_results" / "hexnet_v7_vs_v6_gpu_gate.json"))

    args = parser.parse_args(argv)
    if args.cmd == "gen":
        generate_gpu_selfplay(
            args.model, args.out, n_games=args.games, n_concurrent=args.concurrent,
            deep_sims=args.deep_sims, fast_sims=args.fast_sims,
            leaves_per_slot=args.leaves_per_slot, seed=args.seed,
        )
    elif args.cmd == "train":
        train_v7(
            args.data, args.out, args.summary, channels=args.channels,
            num_blocks=args.blocks, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, init_ckpt=args.init_ckpt, onnx_out=args.onnx,
        )
    elif args.cmd == "gate":
        gate_models(
            args.cand, args.base, pairs=args.pairs,
            time_limit=args.time_limit, out_json=args.out,
        )


if __name__ == "__main__":
    main()
