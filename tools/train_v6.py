# -*- coding: utf-8 -*-
"""Generate high-strength C11+H-Search self-play data and train HexNetV6 (RTX 5060 BF16).

Saves all outputs under ``evaluation/training/`` and ``models/hex_model_v6*.pt``
(plus optional ONNX export ``models/hex_model_v6.onnx``) without modifying
any HexNetV5 files or competition baselines.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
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
from ai.encode_v6 import (  # noqa: E402
    ENCODING_VERSION_V6,
    NUM_PLANES_V6,
    canonicalize_grid,
    encode_canonical_grid,
    flip_180_canonical,
    move_to_canonical_idx,
)


def _play_selfplay_batch(args):
    batch_id, n_games, time_limit, seed_base, use_nn_teacher = args
    sys.path.insert(0, str(PROJECT_DIR))
    from hex_board import BLUE, COLS, RED, ROWS, HexBoard
    from ai.hybrid_ai import HybridAI
    from ai.native_mcts import NativeSearchConfig

    rng = random.Random(seed_base + batch_id * 1009)
    cfg = NativeSearchConfig(
        num_threads=1,
        use_lgr2=True,
        lgr2_prob=0.45,
        use_hsearch_vc=True,
        use_inferior_fill=True,
        vc_time_ms=8.0,
    )
    ai = HybridAI(
        time_limit=time_limit,
        seed=seed_base + batch_id * 37,
        use_neural_prior=bool(use_nn_teacher),
        native_config=cfg,
    )
    canons, is_first, policies, values, owners = [], [], [], [], []
    try:
        for _ in range(n_games):
            b = HexBoard()
            # Opening diversification: 0..3 random interior ply so games cover rich shapes
            n_rand = rng.choice((0, 1, 2, 2, 3))
            cur = RED
            for _p in range(n_rand):
                interior = [(q, r) for r in range(2, 9) for q in range(2, 9) if b.is_empty(q, r)]
                if not interior:
                    break
                q, r = rng.choice(interior)
                b.place(q, r, cur)
                cur = BLUE if cur == RED else RED

            game_steps = []
            while not b.has_won(RED) and not b.has_won(BLUE):
                move, _ = ai.choose_move(b, cur)
                exp = ai.last_explanation
                pol = np.zeros(ROWS * COLS, dtype=np.float32)
                root_q = None
                if exp is not None and exp.candidates:
                    total_v = sum(float(c.get("visits") or 0) for c in exp.candidates)
                    if total_v > 0:
                        for c in exp.candidates:
                            mv = c.get("move")
                            v = float(c.get("visits") or 0)
                            if mv is not None and v > 0:
                                pol[move_to_canonical_idx(mv[0], mv[1], cur)] += v / total_v
                        s0 = exp.candidates[0].get("score")
                        if s0 is not None and exp.score_type == "蒙特卡洛胜率":
                            root_q = float(s0) * 2.0 - 1.0
                if pol.sum() <= 0:
                    pol[move_to_canonical_idx(move[0], move[1], cur)] = 1.0
                else:
                    pol /= pol.sum()

                canon = canonicalize_grid(b.grid, cur)
                game_steps.append((canon, cur == RED, pol, root_q, cur))
                b.place(move[0], move[1], cur)
                cur = BLUE if cur == RED else RED

            winner = RED if b.has_won(RED) else BLUE
            final_grid = np.asarray(b.grid, dtype=np.int8)
            for canon, first_flag, pol, root_q, p_color in game_steps:
                z = 1.0 if winner == p_color else -1.0
                v_tgt = z if root_q is None else (0.65 * z + 0.35 * root_q)
                fg_canon = final_grid if p_color == RED else final_grid.T
                own = (fg_canon == p_color).astype(np.float32).reshape(-1)
                canons.append(canon)
                is_first.append(1 if first_flag else 0)
                policies.append(pol)
                values.append(float(v_tgt))
                owners.append(own)
    finally:
        ai.close()

    return (
        np.asarray(canons, dtype=np.int8),
        np.asarray(is_first, dtype=np.uint8),
        np.asarray(policies, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(owners, dtype=np.float32),
    )


def generate_dataset(out_npz, n_games=600, time_limit=0.14, workers=10, seed=20261219, use_nn_teacher=False):
    t0 = time.perf_counter()
    per_worker = max(1, (n_games + workers - 1) // workers)
    jobs = []
    remaining = n_games
    idx = 0
    while remaining > 0:
        cnt = min(per_worker, remaining)
        jobs.append((idx, cnt, time_limit, seed, use_nn_teacher))
        remaining -= cnt
        idx += 1

    parts = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_play_selfplay_batch, j) for j in jobs]
        for fut in as_completed(futs):
            parts.append(fut.result())

    canons = np.concatenate([p[0] for p in parts], axis=0)
    is_first = np.concatenate([p[1] for p in parts], axis=0)
    policies = np.concatenate([p[2] for p in parts], axis=0)
    values = np.concatenate([p[3] for p in parts], axis=0)
    owners = np.concatenate([p[4] for p in parts], axis=0)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        canons=canons,
        is_first=is_first,
        policies=policies,
        values=values,
        owners=owners,
    )
    dt = time.perf_counter() - t0
    print(f"Generated {n_games} games -> {len(canons)} raw positions in {dt:.1f}s ({out_path})")
    return out_path


def _encode_dataset_to_tensor(canons, is_first, policies, values, owners, augment_flip=True):
    xs, ps, vs, os_ = [], [], [], []
    for i in range(len(canons)):
        c = canons[i]
        f = bool(is_first[i])
        p = policies[i]
        o = owners[i]
        xs.append(encode_canonical_grid(c, is_first_player=f))
        ps.append(p)
        vs.append(values[i])
        os_.append(o)
        if augment_flip:
            cf, pf, of = flip_180_canonical(c, p, o)
            xs.append(encode_canonical_grid(cf, is_first_player=f))
            ps.append(pf)
            vs.append(values[i])
            os_.append(of)
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ps, dtype=np.float32),
        np.asarray(vs, dtype=np.float32),
        np.asarray(os_, dtype=np.float32),
    )


def train_v6(data_npz, out_pt, summary_json, *, channels=96, num_blocks=8,
             epochs=14, batch_size=256, lr=2e-3, onnx_out=None, init_ckpt=None):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from ai.model_v6 import HexNetV6, model_metadata_v6

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Training HexNetV6 ({num_blocks}x{channels}) on {device} (bf16={use_bf16})")

    data_paths = [Path(p.strip()) for p in str(data_npz).split(",") if p.strip()]
    parts = [np.load(p) for p in data_paths]
    canons = np.concatenate([d["canons"] for d in parts], axis=0)
    is_first = np.concatenate([d["is_first"] for d in parts], axis=0)
    policies = np.concatenate([d["policies"] for d in parts], axis=0)
    values = np.concatenate([d["values"] for d in parts], axis=0)
    owners = np.concatenate([d["owners"] for d in parts], axis=0)

    n = len(canons)
    rng = np.random.default_rng(20261219)
    perm = rng.permutation(n)
    split = int(n * 0.90)
    tr_idx, va_idx = perm[:split], perm[split:]

    print("Encoding train/val 12-plane canonical tensors...")
    x_tr, p_tr, v_tr, o_tr = _encode_dataset_to_tensor(
        canons[tr_idx], is_first[tr_idx], policies[tr_idx], values[tr_idx], owners[tr_idx], augment_flip=True
    )
    x_va, p_va, v_va, o_va = _encode_dataset_to_tensor(
        canons[va_idx], is_first[va_idx], policies[va_idx], values[va_idx], owners[va_idx], augment_flip=False
    )

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(p_tr), torch.from_numpy(v_tr), torch.from_numpy(o_tr)),
        batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"),
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(p_va), torch.from_numpy(v_va), torch.from_numpy(o_va)),
        batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"),
    )

    model = HexNetV6(channels=channels, num_blocks=num_blocks).to(device)
    if init_ckpt and Path(init_ckpt).is_file():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        print(f"Warm-started HexNetV6 from {init_ckpt}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = 1e9
    best_metrics = {}
    out_pt = Path(out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        t0 = time.perf_counter()
        for xb, pb, vb, ob in tr_loader:
            xb = xb.to(device, non_blocking=True)
            pb = pb.to(device, non_blocking=True)
            vb = vb.to(device, non_blocking=True)
            ob = ob.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pl, vp, ol = model(xb)
                loss_p = -(pb * F.log_softmax(pl, dim=1)).sum(dim=1).mean()
                loss_v = F.mse_loss(vp, vb)
                loss_o = F.binary_cross_entropy_with_logits(ol, ob)
                loss = loss_p + 1.5 * loss_v + 0.35 * loss_o
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()) * len(xb)
        sched.step()
        tr_loss /= max(1, len(x_tr))

        model.eval()
        vp_loss = vv_loss = vo_loss = 0.0
        top1_ok = sign_ok = total_v = 0
        with torch.no_grad():
            for xb, pb, vb, ob in va_loader:
                xb = xb.to(device, non_blocking=True)
                pb = pb.to(device, non_blocking=True)
                vb = vb.to(device, non_blocking=True)
                ob = ob.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pl, vp, ol = model(xb)
                    lp = -(pb * F.log_softmax(pl, dim=1)).sum(dim=1).mean()
                    lv = F.mse_loss(vp, vb)
                    lo = F.binary_cross_entropy_with_logits(ol, ob)
                bs = len(xb)
                vp_loss += float(lp.item()) * bs
                vv_loss += float(lv.item()) * bs
                vo_loss += float(lo.item()) * bs
                top1_ok += int((pl.argmax(dim=1) == pb.argmax(dim=1)).sum().item())
                sign_ok += int(((vp >= 0) == (vb >= 0)).sum().item())
                total_v += bs
        vp_loss /= max(1, total_v)
        vv_loss /= max(1, total_v)
        vo_loss /= max(1, total_v)
        tot_va = vp_loss + 1.5 * vv_loss + 0.35 * vo_loss
        top1 = top1_ok / max(1, total_v)
        sign_acc = sign_ok / max(1, total_v)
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
        print(f"ep {ep:02d}/{epochs}: tr={tr_loss:.3f} vp={vp_loss:.3f} vv={vv_loss:.3f} vo={vo_loss:.3f} top1={top1*100:.1f}% sign={sign_acc*100:.1f}% ({dt:.1f}s)", flush=True)
        if tot_va < best_loss:
            best_loss = tot_va
            best_metrics = row
            ckpt = {
                "state_dict": model.state_dict(),
                "metadata": model_metadata_v6(channels=channels, num_blocks=num_blocks),
                "metrics": row,
            }
            torch.save(ckpt, out_pt)

    if onnx_out:
        onnx_path = Path(onnx_out)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        best_ckpt = torch.load(out_pt, map_location="cpu", weights_only=False)
        cpu_model = HexNetV6(channels=channels, num_blocks=num_blocks)
        cpu_model.load_state_dict(best_ckpt["state_dict"])
        cpu_model.eval()
        dummy = torch.zeros(1, NUM_PLANES_V6, ROWS, COLS, dtype=torch.float32)
        torch.onnx.export(
            cpu_model,
            dummy,
            str(onnx_path),
            input_names=["board"],
            output_names=["policy_logits", "value", "ownership_logits"],
            dynamic_axes={"board": {0: "batch"}, "policy_logits": {0: "batch"}, "value": {0: "batch"}, "ownership_logits": {0: "batch"}},
            opset_version=17,
        )
        print(f"Exported ONNX: {onnx_path}")

    summary = {
        "encoding_version": ENCODING_VERSION_V6,
        "channels": channels,
        "num_blocks": num_blocks,
        "device": str(device),
        "raw_samples": int(n),
        "train_samples_aug": int(len(x_tr)),
        "val_samples": int(len(x_va)),
        "best_metrics": best_metrics,
        "history": history,
    }
    sum_path = Path(summary_json)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {sum_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="HexNetV6 self-play & training pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gp = sub.add_parser("gen")
    gp.add_argument("--games", type=int, default=600)
    gp.add_argument("--time-limit", type=float, default=0.14)
    gp.add_argument("--workers", type=int, default=10)
    gp.add_argument("--out", default=str(WORKSPACE_ROOT / "evaluation" / "training" / "v6_selfplay_gen0.npz"))
    gp.add_argument("--seed", type=int, default=20261219)
    gp.add_argument("--use-nn-teacher", action="store_true")

    tp = sub.add_parser("train")
    tp.add_argument("--data", default=str(WORKSPACE_ROOT / "evaluation" / "training" / "v6_selfplay_gen0.npz"))
    tp.add_argument("--out", default=str(WORKSPACE_ROOT / "models" / "hex_model_v6.pt"))
    tp.add_argument("--onnx", default=str(WORKSPACE_ROOT / "models" / "hex_model_v6.onnx"))
    tp.add_argument("--summary", default=str(WORKSPACE_ROOT / "evaluation" / "training" / "train_v6_summary.json"))
    tp.add_argument("--channels", type=int, default=96)
    tp.add_argument("--blocks", type=int, default=8)
    tp.add_argument("--epochs", type=int, default=14)
    tp.add_argument("--batch-size", type=int, default=256)
    tp.add_argument("--lr", type=float, default=2e-3)
    tp.add_argument("--init-ckpt", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "gen":
        generate_dataset(args.out, n_games=args.games, time_limit=args.time_limit,
                         workers=args.workers, seed=args.seed, use_nn_teacher=args.use_nn_teacher)
    elif args.cmd == "train":
        train_v6(args.data, args.out, args.summary, channels=args.channels,
                 num_blocks=args.blocks, epochs=args.epochs, batch_size=args.batch_size,
                 lr=args.lr, onnx_out=args.onnx, init_ckpt=args.init_ckpt)


if __name__ == "__main__":
    main()
