# -*- coding: utf-8 -*-
"""Serial wall-clock head-to-head arena evaluator (for accurate multi-thread benchmarks).

Avoids CPU oversubscription when benchmarking multi-threaded C11 engines (e.g., 12t vs 1t
or v2 multi-threaded DLL vs backed-up v1 single-threaded DLL). Writes JSON results under
``evaluation/benchmark_results/``.
"""
import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hex_board import BLUE, RED, HexBoard  # noqa: E402
from ai.hybrid_ai import HybridAI  # noqa: E402
from ai.native_mcts import NativeSearchConfig  # noqa: E402


def _wilson(wins, n):
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = wins / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [round(max(0.0, c - m) * 100, 2), round(min(1.0, c + m) * 100, 2)]


def _elo_diff(win_rate):
    if win_rate <= 0.001:
        return 600.0 if win_rate > 0.5 else -600.0
    if win_rate >= 0.999:
        return 600.0
    return round(400.0 * math.log10(win_rate / (1.0 - win_rate)), 1)


def _openings():
    return [
        [(5, 5, RED), (5, 4, BLUE)],
        [(5, 5, RED), (6, 4, BLUE)],
        [(5, 5, RED), (4, 6, BLUE)],
        [(5, 5, RED), (6, 3, BLUE)],
        [(5, 5, RED), (4, 5, BLUE)],
        [(5, 5, RED), (7, 4, BLUE)],
        [(5, 5, RED), (5, 6, BLUE)],
        [(4, 5, RED), (5, 5, BLUE)],
        [(6, 5, RED), (5, 5, BLUE)],
        [(5, 4, RED), (5, 5, BLUE)],
    ]


def run_serial_match(name, make_a, make_b, n_pairs=10, out_path=None):
    ops = _openings()
    t0 = time.perf_counter()
    wa = ra = ba = 0
    total_moves = 0
    sims_a = []
    sims_b = []
    ms_a = []
    ms_b = []
    vc_a = 0
    mp_a = 0

    for p in range(n_pairs):
        op = ops[p % len(ops)]
        for swap in (0, 1):
            b = HexBoard()
            for q, r, c in op:
                b.place(q, r, c)
            ai_a = make_a(20261219 + p * 31 + swap * 7)
            ai_b = make_b(20261219 + p * 31 + swap * 7 + 50000)
            red_ai = ai_a if swap == 0 else ai_b
            blue_ai = ai_b if swap == 0 else ai_a
            cur = RED if len(op) % 2 == 0 else BLUE
            try:
                while not b.has_won(RED) and not b.has_won(BLUE):
                    ai = red_ai if cur == RED else blue_ai
                    ts = time.perf_counter()
                    mv, _ = ai.choose_move(b, cur)
                    dt_ms = (time.perf_counter() - ts) * 1000.0
                    exp = ai.last_explanation
                    it = int(exp.metadata.get("iterations", 0)) if exp else 0
                    if ai is ai_a:
                        ms_a.append(dt_ms)
                        if it > 0:
                            sims_a.append(it)
                        if exp:
                            vf = int(exp.metadata.get("vc_flags", 0))
                            if vf & 1:
                                vc_a += 1
                            if vf & 2:
                                mp_a += 1
                    else:
                        ms_b.append(dt_ms)
                        if it > 0:
                            sims_b.append(it)
                    b.place(mv[0], mv[1], cur)
                    total_moves += 1
                    cur = BLUE if cur == RED else RED
                winner = RED if b.has_won(RED) else BLUE
                a_color = RED if swap == 0 else BLUE
                if winner == a_color:
                    wa += 1
                    if a_color == RED:
                        ra += 1
                    else:
                        ba += 1
            finally:
                ai_a.close()
                ai_b.close()

    n = n_pairs * 2
    wr = wa / n
    summary = {
        "name": name,
        "games": n,
        "wins_a": wa,
        "win_rate_a": round(wr * 100, 2),
        "elo_diff_a": _elo_diff(wr),
        "ci95": _wilson(wa, n),
        "red_a": f"{ra}/{n_pairs}",
        "blue_a": f"{ba}/{n_pairs}",
        "avg_moves": round(total_moves / n, 2),
        "avg_sims_a": round(sum(sims_a) / max(1, len(sims_a)), 0),
        "avg_sims_b": round(sum(sims_b) / max(1, len(sims_b)), 0),
        "avg_ms_a": round(sum(ms_a) / max(1, len(ms_a)), 1),
        "avg_ms_b": round(sum(ms_b) / max(1, len(ms_b)), 1),
        "vc_wins_a": vc_a,
        "mustplay_hits_a": mp_a,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serial wall-clock Hex arena evaluator")
    parser.add_argument("--mode", choices=("12t_vs_1t", "shared8_vs_1t", "shared_vs_rootpar", "16t_vs_8t", "nn_vs_nonn_12t", "deep_vs_fast"), default="shared8_vs_1t")
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--time-limit", type=float, default=0.20)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    tl = args.time_limit
    if args.mode == "12t_vs_1t":
        a = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=12, use_shared_tree=True))
        b = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=1))
    elif args.mode == "shared8_vs_1t":
        a = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=8, use_shared_tree=True))
        b = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=1))
    elif args.mode == "shared_vs_rootpar":
        a = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=8, use_shared_tree=True))
        b = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=8, use_shared_tree=False))
    elif args.mode == "16t_vs_8t":
        a = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=16))
        b = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=8))
    elif args.mode == "nn_vs_nonn_12t":
        a = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=True, native_config=NativeSearchConfig(num_threads=12))
        b = lambda s: HybridAI(time_limit=tl, seed=s, use_neural_prior=False, native_config=NativeSearchConfig(num_threads=12))
    else:
        a = lambda s: HybridAI(time_limit=1.00, seed=s, use_neural_prior=True, candidate_limit=60, native_config=NativeSearchConfig(num_threads=12, vc_time_ms=25.0))
        b = lambda s: HybridAI(time_limit=0.20, seed=s, use_neural_prior=True, candidate_limit=52, native_config=NativeSearchConfig(num_threads=1, vc_time_ms=8.0))

    out = args.out or str(WORKSPACE_ROOT / "evaluation" / "benchmark_results" / f"arena_{args.mode}.json")
    run_serial_match(args.mode, a, b, n_pairs=args.pairs, out_path=out)


if __name__ == "__main__":
    main()
