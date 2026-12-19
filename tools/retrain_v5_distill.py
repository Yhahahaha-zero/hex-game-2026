# -*- coding: utf-8 -*-
"""使用强版 HybridAI (MCTS-RAVE + Solver) 并行自博弈与对弈蒸馏重训 HexNetV5。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.encode import encode_board
from ai.model_v5 import (
    ENCODING_VERSION,
    MODEL_NAME,
    MODEL_VERSION,
    POLICY_SIZE,
    HexNetV5,
    get_legal_mask,
    move_to_index,
)
from hex_board import BLUE, COLS, EMPTY, RED, ROWS
from hex_engine import HexEngine, STATE_PLAYING


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_soft_policy_and_value(ai, board, chosen_move):
    """从 HybridAI 的 last_explanation 中提取软策略分布（visits 加权）与根节点胜率估值。"""
    policy = np.zeros(POLICY_SIZE, dtype=np.float32)
    root_q = None
    explanation = getattr(ai, "last_explanation", None)
    if explanation is not None:
        candidates = getattr(explanation, "candidates", ()) or ()
        total_visits = 0.0
        weighted_q = 0.0
        for item in candidates:
            move = item.get("move")
            visits = item.get("visits")
            score = item.get("score")
            if move is None or visits is None or visits <= 0:
                continue
            q, r = move
            if board.in_range(q, r) and board.is_empty(q, r):
                policy[move_to_index(q, r)] = float(visits)
                total_visits += float(visits)
                if score is not None:
                    weighted_q += float(visits) * float(score)
        if total_visits > 0.0:
            policy /= total_visits
            # 略微强化最终胜出着法，同时保留访问分布作为软标签
            chosen_idx = move_to_index(*chosen_move)
            policy[chosen_idx] = max(policy[chosen_idx], 0.25)
            policy /= float(policy.sum())
            if getattr(explanation, "score_type", "") == "蒙特卡洛胜率":
                root_q = float(np.clip(2.0 * (weighted_q / total_visits) - 1.0, -1.0, 1.0))
            return policy, root_q
    policy[move_to_index(*chosen_move)] = 1.0
    return policy, root_q


def _augment_4x_symmetries(state_np, policy_np, legal_mask_np):
    """Hex 4重精确对称增强：恒等、180°旋转、颜色转置、颜色转置+180°。"""
    p2d = policy_np.reshape(ROWS, COLS)
    m2d = legal_mask_np.reshape(ROWS, COLS)

    # 1) 恒等
    s0, p0, m0 = state_np, policy_np, legal_mask_np
    # 2) 180° 旋转: (r, q) -> (10-r, 10-q)
    s1 = state_np[:, ::-1, ::-1].copy()
    p1 = policy_np[::-1].copy()
    m1 = legal_mask_np[::-1].copy()
    # 3) 颜色转置: (r, q) -> (q, r) 且切换红/蓝通道2
    s2 = np.empty_like(state_np)
    s2[0] = state_np[0].T
    s2[1] = state_np[1].T
    s2[2] = 1.0 - state_np[2]
    p2 = p2d.T.reshape(POLICY_SIZE).copy()
    m2 = m2d.T.reshape(POLICY_SIZE).copy()
    # 4) 颜色转置 + 180° 旋转
    s3 = s2[:, ::-1, ::-1].copy()
    p3 = p2[::-1].copy()
    m3 = m2[::-1].copy()

    return (
        (s0, p0, m0),
        (s1, p1, m1),
        (s2, p2, m2),
        (s3, p3, m3),
    )


def _generate_worker_games(args):
    """子进程：并行生成强 C11 教师对局样本（含开局多样化、软价值融合与 4 重对称增强）。"""
    worker_seed, game_count, teacher_time_limit, vs_strategic_ratio, value_blend, teacher_use_nn = args
    from ai.hybrid_ai import HybridAI
    from ai.strategic_ai import StrategicAI

    rng = random.Random(worker_seed)
    opening_pool = [
        (5, 5), (4, 6), (6, 4), (5, 4), (5, 6),
        (4, 5), (6, 5), (3, 7), (7, 3), (4, 7), (6, 3),
        (3, 6), (7, 4), (5, 3), (5, 7), (4, 4), (6, 6),
    ]
    states_out = []
    policies_out = []
    masks_out = []
    values_out = []

    for g_idx in range(game_count):
        engine = HexEngine("Red", "Blue")
        vs_strategic = rng.random() < vs_strategic_ratio
        red_is_teacher = (not vs_strategic) or (g_idx % 2 == 0)
        blue_is_teacher = (not vs_strategic) or (not red_is_teacher)

        red_ai = (
            HybridAI(
                time_limit=teacher_time_limit,
                seed=rng.randint(1, 10_000_000),
                use_neural_prior=teacher_use_nn,
            )
            if red_is_teacher else StrategicAI()
        )
        blue_ai = (
            HybridAI(
                time_limit=teacher_time_limit,
                seed=rng.randint(1, 10_000_000),
                use_neural_prior=teacher_use_nn,
            )
            if blue_is_teacher else StrategicAI()
        )

        # 前 0~3 手轻度开局随机化，显著拓宽中腹与攻防局面多样性
        random_plies = rng.choice((0, 1, 2, 2, 3))
        game_records = []
        ply = 0
        try:
            while engine.state == STATE_PLAYING:
                board = engine.board
                color = engine.current_color
                ai = red_ai if color == RED else blue_ai
                is_teacher = red_is_teacher if color == RED else blue_is_teacher

                if ply < random_plies:
                    legal_open = [m for m in opening_pool if board.is_empty(*m)]
                    move = rng.choice(legal_open) if legal_open else rng.choice(board.legal_moves())
                    reason = "diverse-opening"
                    record_sample = False
                else:
                    move, reason = ai.choose_move(board, color)
                    record_sample = is_teacher

                if record_sample:
                    st = encode_board(board, color).numpy()
                    mk = get_legal_mask(board, "cpu").numpy()
                    pi, root_q = _extract_soft_policy_and_value(ai, board, move)
                    game_records.append((st, pi, mk, color, root_q))

                engine.play_move(move[0], move[1], reason=reason)
                ply += 1
        finally:
            if hasattr(red_ai, "close"):
                red_ai.close()
            if hasattr(blue_ai, "close"):
                blue_ai.close()

        winner = engine.winner_color
        for st, pi, mk, color, root_q in game_records:
            z = 1.0 if color == winner else -1.0
            if root_q is not None and value_blend > 0.0:
                val = (1.0 - value_blend) * z + value_blend * root_q
            else:
                val = z
            for aug_s, aug_p, aug_m in _augment_4x_symmetries(st, pi, mk):
                states_out.append(aug_s)
                policies_out.append(aug_p)
                masks_out.append(aug_m)
                values_out.append(val)

    return (
        np.asarray(states_out, dtype=np.float32),
        np.asarray(policies_out, dtype=np.float32),
        np.asarray(masks_out, dtype=np.bool_),
        np.asarray(values_out, dtype=np.float32),
    )


def generate_dataset(games: int, workers: int, teacher_time_limit: float,
                     vs_strategic_ratio: float, seed: int,
                     value_blend: float = 0.35, teacher_use_nn: bool = False):
    workers = max(1, min(workers, games))
    per_worker = [games // workers + (1 if i < games % workers else 0) for i in range(workers)]
    tasks = [
        (seed + i * 1009, count, teacher_time_limit, vs_strategic_ratio, value_blend, teacher_use_nn)
        for i, count in enumerate(per_worker)
        if count > 0
    ]
    all_s, all_p, all_m, all_v = [], [], [], []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(_generate_worker_games, t) for t in tasks]
        done_workers = 0
        for fut in as_completed(futures):
            s, p, m, v = fut.result()
            if len(s) > 0:
                all_s.append(s)
                all_p.append(p)
                all_m.append(m)
                all_v.append(v)
            done_workers += 1
            print(
                f"[DATA] worker {done_workers}/{len(tasks)} done "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    states = np.concatenate(all_s, axis=0)
    policies = np.concatenate(all_p, axis=0)
    masks = np.concatenate(all_m, axis=0)
    values = np.concatenate(all_v, axis=0)
    return states, policies, masks, values


def train_hexnet_v5(states, policies, masks, values, *, epochs=24,
                    batch_size=256, lr=1.5e-3, weight_decay=1e-4, seed=20261215):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.get_num_threads() > 12:
        torch.set_num_threads(12)

    n = len(states)
    # 按每组 4 个对称样本分组切分训练/验证集，防止对称泄漏
    num_groups = n // 4
    group_perm = np.random.permutation(num_groups)
    val_groups = max(1, int(num_groups * 0.10))
    val_g = group_perm[:val_groups]
    train_g = group_perm[val_groups:]
    val_idx = np.concatenate([np.arange(g * 4, g * 4 + 4) for g in val_g])
    train_idx = np.concatenate([np.arange(g * 4, g * 4 + 4) for g in train_g])

    x_train = torch.from_numpy(states[train_idx])
    p_train = torch.from_numpy(policies[train_idx])
    m_train = torch.from_numpy(masks[train_idx])
    v_train = torch.from_numpy(values[train_idx])

    x_val = torch.from_numpy(states[val_idx])
    p_val = torch.from_numpy(policies[val_idx])
    m_val = torch.from_numpy(masks[val_idx])
    v_val = torch.from_numpy(values[val_idx])

    model = HexNetV5()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_val_loss = float("inf")
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train))
        tr_p_loss = 0.0
        tr_v_loss = 0.0
        batches = 0
        for start in range(0, len(x_train), batch_size):
            idx = order[start:start + batch_size]
            xb = x_train[idx]
            pb = p_train[idx]
            mb = m_train[idx]
            vb = v_train[idx]

            logits, pred_v = model(xb)
            masked_logits = logits.masked_fill(~mb, -1e9)
            log_probs = F.log_softmax(masked_logits, dim=1)
            policy_loss = -(pb * log_probs).sum(dim=1).mean()
            value_loss = F.mse_loss(pred_v, vb)
            loss = policy_loss + 1.0 * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_p_loss += float(policy_loss.item())
            tr_v_loss += float(value_loss.item())
            batches += 1

        scheduler.step()
        model.eval()
        with torch.no_grad():
            v_logits, v_pred = model(x_val)
            v_masked = v_logits.masked_fill(~m_val, -1e9)
            v_logp = F.log_softmax(v_masked, dim=1)
            val_p_loss = float((-(p_val * v_logp).sum(dim=1).mean()).item())
            val_v_loss = float(F.mse_loss(v_pred, v_val).item())
            val_total = val_p_loss + val_v_loss
            top1 = float((v_masked.argmax(dim=1) == p_val.argmax(dim=1)).float().mean().item())
            val_acc = float(((v_pred >= 0) == (v_val >= 0)).float().mean().item())

        row = {
            "epoch": epoch,
            "train_policy_loss": round(tr_p_loss / max(1, batches), 4),
            "train_value_loss": round(tr_v_loss / max(1, batches), 4),
            "val_policy_loss": round(val_p_loss, 4),
            "val_value_loss": round(val_v_loss, 4),
            "val_top1_acc": round(top1 * 100.0, 2),
            "val_value_sign_acc": round(val_acc * 100.0, 2),
        }
        history.append(row)
        if val_total < best_val_loss:
            best_val_loss = val_total
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            print(
                f"[TRAIN] epoch {epoch:>2}/{epochs} | "
                f"val_p={val_p_loss:.3f} val_v={val_v_loss:.3f} | "
                f"top1={top1*100:.1f}% val_sign={val_acc*100:.1f}%",
                flush=True,
            )

    model.load_state_dict(best_state)
    return model, history


def main():
    parser = argparse.ArgumentParser(description="Distill upgraded HybridAI into HexNetV5")
    parser.add_argument("--games", type=int, default=240)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--teacher-ms", type=float, default=80.0)
    parser.add_argument("--vs-strategic-ratio", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--value-blend", type=float, default=0.35)
    parser.add_argument("--teacher-use-nn", action="store_true")
    parser.add_argument(
        "--output",
        type=str,
        default=str(WORKSPACE_ROOT / "models" / "hex_model_v5_distilled.pt"),
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default=str(WORKSPACE_ROOT / "evaluation" / "training" / "distill_v5_summary.json"),
    )
    args = parser.parse_args()

    started = time.perf_counter()
    print(
        f"[START] generating {args.games} teacher games "
        f"(workers={args.workers}, teacher={args.teacher_ms}ms, "
        f"value_blend={args.value_blend}, teacher_nn={args.teacher_use_nn})...",
        flush=True,
    )
    states, policies, masks, values = generate_dataset(
        games=args.games,
        workers=args.workers,
        teacher_time_limit=args.teacher_ms / 1000.0,
        vs_strategic_ratio=args.vs_strategic_ratio,
        seed=args.seed,
        value_blend=args.value_blend,
        teacher_use_nn=args.teacher_use_nn,
    )
    gen_sec = time.perf_counter() - started
    print(f"[DATA] collected {len(states)} augmented samples in {gen_sec:.1f}s", flush=True)

    train_started = time.perf_counter()
    model, history = train_hexnet_v5(
        states, policies, masks, values,
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
    )
    train_sec = time.perf_counter() - train_started

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "encoding_version": ENCODING_VERSION,
        "model_state_dict": model.state_dict(),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "teacher": "HybridAI-C11-RAVE-Solver-VC",
        "games": args.games,
        "samples": int(len(states)),
        "final_metrics": history[-1],
    }
    torch.save(checkpoint, output_path)
    digest = _sha256(output_path)
    sha_path = output_path.with_suffix(output_path.suffix + ".sha256")
    sha_path.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output_model": str(output_path),
        "sha256": digest,
        "games": args.games,
        "samples": int(len(states)),
        "teacher_ms": args.teacher_ms,
        "value_blend": args.value_blend,
        "gen_seconds": round(gen_sec, 2),
        "train_seconds": round(train_sec, 2),
        "history": history,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {output_path} (sha256={digest[:12]}...)", flush=True)
    print(f"[SUMMARY] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
