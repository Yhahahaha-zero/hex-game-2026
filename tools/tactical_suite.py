# -*- coding: utf-8 -*-
"""Hex tactical puzzle suite evaluator (writes JSON report under evaluation/)."""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hex_board import BLUE, RED, HexBoard, cell_name  # noqa: E402
from ai.hybrid_ai import HybridAI  # noqa: E402
from ai.native_mcts import NativeSearchConfig  # noqa: E402


def _build_puzzles():
    """Curated 11x11 Hex tactical suite using internal (q, r) coordinates."""
    return [
        {
            "id": "win_immediate_edge",
            "category": "immediate_win",
            "to_move": RED,
            "red": [(0, r) for r in range(10)],
            "blue": [(5, 5), (6, 5), (4, 6), (7, 4)],
            "expected": [(0, 10)],
        },
        {
            "id": "win_immediate_corner_dual_edge",
            "category": "corner_topology",
            "to_move": BLUE,
            "red": [(5, 5), (6, 4), (4, 6), (5, 3)],
            "blue": [(q, 0) for q in range(1, 11)],
            "expected": [(0, 0)],
        },
        {
            "id": "block_immediate_red_win",
            "category": "immediate_block",
            "to_move": BLUE,
            "red": [(10, r) for r in range(1, 11)],
            "blue": [(5, 5), (4, 5), (6, 4), (3, 6)],
            "expected": [(10, 0)],
        },
        {
            "id": "create_double_threat",
            "category": "double_threat",
            "to_move": RED,
            "red": [(2, 10), (8, 0), (7, 1), (6, 3), (6, 5),
                    (6, 6), (5, 7), (3, 8), (4, 8), (2, 9)],
            "blue": [],
            "expected": [(6, 4)],
        },
        {
            "id": "avoid_opp_double_threat",
            "category": "double_threat_defense",
            "to_move": BLUE,
            "red": [(2, 10), (8, 0), (7, 1), (6, 3), (6, 5),
                    (6, 6), (5, 7), (3, 8), (4, 8), (2, 9)],
            "blue": [],
            "expected": [(6, 4)],
        },
        {
            "id": "save_stone_bridge_mid",
            "category": "bridge_save",
            "to_move": RED,
            "red": [(5, 0), (5, 1), (5, 2), (5, 3), (5, 4),
                    (4, 6), (4, 7), (4, 8), (4, 9), (4, 10)],
            "blue": [(4, 5), (0, 2), (1, 2), (2, 2), (3, 2)],
            "expected": [(5, 5)],
        },
        {
            "id": "save_2row_edge_top",
            "category": "edge2_template",
            "to_move": RED,
            "red": [(5, r) for r in range(1, 10)] + [(4, 10), (5, 10)],
            "blue": [(5, 0), (0, 5), (1, 5), (2, 5)],
            "expected": [(6, 0)],
        },
        {
            "id": "save_2row_edge_blue_left",
            "category": "edge2_template",
            "to_move": BLUE,
            "red": [(0, 4), (4, 0), (4, 1), (4, 2)],
            "blue": [(q, 4) for q in range(1, 11)],
            "expected": [(0, 5)],
        },
        {
            "id": "save_3row_wing_top",
            "category": "edge3_template",
            "to_move": RED,
            "red": [(5, r) for r in range(2, 11)],
            "blue": [(5, 1), (0, 4), (1, 4), (2, 4)],
            "expected": [(6, 1), (6, 0), (5, 0), (7, 0)],
        },
        {
            "id": "save_3row_center_cut_ziggurat",
            "category": "edge3_ziggurat",
            "to_move": RED,
            "red": [(5, r) for r in range(2, 11)],
            "blue": [(6, 0), (0, 4), (1, 4), (2, 4)],
            # Against Ziggurat center cut (6,0), safe winning continuations include (5,1), (6,1), (4,1), or (7,1) bridge+edge2
            "expected": [(5, 1), (6, 1), (4, 1), (7, 1)],
        },
        {
            "id": "pairing_vc_forced_red",
            "category": "vc_pairing",
            "to_move": RED,
            # (5,0)-(5,8) chain + 2nd-row bridge at (5,9) connecting to (5,10)/(4,10)
            "red": [(5, r) for r in range(9)],
            "blue": [(0, 0), (1, 0), (2, 0), (0, 1)],
            "expected": [(5, 9), (4, 9), (5, 10), (4, 10), (6, 9)],
        },
        {
            "id": "pairing_vc_three_step_bridge",
            "category": "vc_pairing",
            "to_move": RED,
            # Top chain (5,0)-(5,4), gap bridge to (6,2)? Wait: (5,4) to (4,6) bridge {(4,5),(5,5)} + (4,6) to (5,8) wait:
            # exact valid chain of disjoint 2-empty bridges:
            # (5,0)-(5,2) -> (4,4) [bridge (4,3),(5,3)] -> (4,6) [solid via (4,5)] -> (5,8) [bridge (4,7),(5,7)] -> (4,10) wait:
            # (5,8) to (5,10) is (0,+2) NOT a bridge! Use (5,8) -> (5,9) -> bottom edge via 2-row bridge!
            "red": [(5, 0), (5, 1), (5, 2), (4, 4), (3, 6), (2, 8), (2, 10)],
            "blue": [(0, 3), (1, 3), (8, 5), (9, 5), (7, 7)],
            # Connecting (2,8) and (2,10) or reinforcing bridge (1,9),(2,9) keeps VC intact.
            # Actually playing (2,9) wins directly via VC! Or (3,9) / (1,9) / (3,5) etc.
            "expected": [(2, 9), (1, 9), (3, 9), (4, 3), (5, 3), (3, 5), (4, 5), (2, 7), (3, 7)],
        },
        {
            "id": "avoid_dead_cell_center_ring",
            "category": "inferior_cells",
            "to_move": RED,
            # (5,5) is dead because surrounded by 4 RED stones
            "red": [(5, 4), (6, 4), (6, 5), (5, 6), (4, 6), (4, 5),
                    (5, 0), (5, 1), (5, 2), (5, 3), (5, 7), (5, 8)],
            "blue": [(0, 2), (1, 2), (2, 2), (3, 2), (8, 8)],
            "forbidden": [(5, 5)],
        },
        {
            "id": "wall_ladder_escape_block",
            "category": "ladder",
            "to_move": BLUE,
            "red": [(0, 10), (0, 9), (0, 8), (0, 7)],
            "blue": [(1, 9), (1, 8), (1, 7), (5, 5)],
            "expected": [(1, 6), (0, 6), (2, 6), (2, 5), (1, 5)],
        },
        {
            "id": "captured_edge_skip_win",
            "category": "vc_endgame",
            "to_move": RED,
            # Complete ladder of bridges from r=0 to r=10 except blue plays one cut
            "red": [(5, 0), (5, 1), (4, 3), (4, 4), (3, 6), (3, 7), (3, 8), (3, 9)],
            "blue": [(0, 5), (1, 5), (2, 5), (8, 5), (9, 5), (10, 5)],
            # (3,9) has 2-row bridge to bottom edge (2,10)/(3,10); (5,1)-(4,3) bridge (4,2)/(5,2);
            # (4,4)-(3,6) bridge (3,5)/(4,5) -> RED already has a pairing win! Playing any bridge saver or edge connects
            "expected": [(4, 2), (5, 2), (3, 5), (4, 5), (2, 10), (3, 10), (5, 3), (3, 4)],
        },
        {
            "id": "anti_defeat_edge_block_blue",
            "category": "edge_defense",
            "to_move": BLUE,
            "red": [(5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8)],
            "blue": [(0, 5), (1, 5), (2, 5), (3, 5)],
            # Red threatens bottom via 2-row bridge (5,9) -> must block (5,9) or (4,9)
            "expected": [(5, 9), (4, 9), (5, 10), (4, 10)],
        },
    ]


def _build_master_extra_puzzles():
    """Additional 14 master-tier tactical puzzles (symmetries, IV-templates, corners, ladders, VC)."""
    return [
        {
            "id": "win_corner_bottom_right_red",
            "category": "corner_topology",
            "to_move": RED,
            "red": [(10, r) for r in range(10)],
            "blue": [(5, 5), (4, 5), (6, 4), (3, 6)],
            "expected": [(9, 10), (10, 10)],
        },
        {
            "id": "win_corner_bottom_left_blue",
            "category": "corner_topology",
            "to_move": BLUE,
            "red": [(5, 5), (5, 4), (4, 6), (6, 3)],
            "blue": [(q, 10) for q in range(1, 11)],
            "expected": [(0, 10)],
        },
        {
            "id": "block_blue_2row_right_edge",
            "category": "edge2_template",
            "to_move": BLUE,
            "red": [(10, 5), (5, 0), (5, 1), (5, 2)],
            "blue": [(q, 5) for q in range(0, 10)],
            "expected": [(10, 4)],
        },
        {
            "id": "save_2row_bottom_edge_red",
            "category": "edge2_template",
            "to_move": RED,
            "red": [(5, r) for r in range(10)],
            "blue": [(5, 10), (0, 5), (1, 5), (2, 5)],
            "expected": [(4, 10)],
        },
        {
            "id": "save_stone_bridge_blue_mid",
            "category": "bridge_save",
            "to_move": BLUE,
            "red": [(5, 4), (2, 0), (2, 1), (2, 2), (2, 3)],
            "blue": [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5),
                     (6, 4), (7, 4), (8, 4), (9, 4), (10, 4)],
            "expected": [(5, 5)],
        },
        {
            "id": "blue_double_threat_create",
            "category": "double_threat",
            "to_move": BLUE,
            # Transpose of RED double_threat_board: (q,r) -> (r,q)
            "red": [],
            "blue": [(10, 2), (0, 8), (1, 7), (3, 6), (5, 6),
                     (6, 6), (7, 5), (8, 3), (8, 4), (9, 2)],
            "expected": [(4, 6)],
        },
        {
            "id": "red_avoid_blue_double_threat",
            "category": "double_threat_defense",
            "to_move": RED,
            "red": [],
            "blue": [(10, 2), (0, 8), (1, 7), (3, 6), (5, 6),
                     (6, 6), (7, 5), (8, 3), (8, 4), (9, 2)],
            "expected": [(4, 6)],
        },
        {
            "id": "avoid_dead_cell_edge_trap",
            "category": "inferior_cells",
            "to_move": BLUE,
            # (5,0) touches top edge (2 RED), plus RED at (4,1) and (5,1) -> 4 contiguous RED -> dead!
            "red": [(4, 1), (5, 1), (4, 0), (6, 0)],
            "blue": [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (6, 5), (7, 5), (8, 5), (9, 5)],
            "forbidden": [(5, 0)],
        },
        {
            "id": "blue_3row_wing_left",
            "category": "edge3_template",
            "to_move": BLUE,
            "red": [(1, 5), (5, 0), (5, 1), (5, 2)],
            "blue": [(q, 5) for q in range(2, 11)],
            "expected": [(1, 6), (0, 6), (0, 5), (0, 7)],
        },
        {
            "id": "blue_3row_ziggurat_center",
            "category": "edge3_ziggurat",
            "to_move": BLUE,
            "red": [(0, 6), (5, 0), (5, 1), (5, 2)],
            "blue": [(q, 5) for q in range(2, 11)],
            "expected": [(1, 5), (1, 6), (1, 4), (1, 7)],
        },
        {
            "id": "red_4row_template_approach",
            "category": "edge4_template",
            "to_move": RED,
            "red": [(5, r) for r in range(3, 11)],
            "blue": [(0, 5), (1, 5), (2, 5), (8, 5), (9, 5)],
            # Pushing onto row 1/2 connects via 2-row/3-row template cleanly
            "expected": [(5, 1), (6, 1), (7, 1), (5, 2), (6, 2), (4, 2)],
        },
        {
            "id": "blue_vc_three_bridge_chain",
            "category": "vc_pairing",
            "to_move": BLUE,
            # Transpose of RED pairing chain
            "red": [(3, 0), (3, 1), (5, 8), (5, 9), (7, 7)],
            "blue": [(0, 5), (1, 5), (2, 5), (4, 4), (6, 3), (8, 2), (10, 2)],
            "expected": [(9, 2), (9, 1), (9, 3), (3, 4), (3, 5), (5, 3), (5, 4), (7, 2), (7, 3)],
        },
        {
            "id": "ladder_breaker_center_red",
            "category": "ladder",
            "to_move": RED,
            # Blue running ladder along top edge; RED plays ahead to break it
            "red": [(2, 1), (3, 1), (4, 1), (5, 5), (5, 6)],
            "blue": [(2, 0), (3, 0), (4, 0), (5, 0)],
            "expected": [(5, 1), (6, 1), (6, 0), (7, 0), (5, 2), (6, 2), (7, 1), (7, 2), (6, 3), (8, 1), (8, 2)],
        },
        {
            "id": "mustplay_defense_two_bridge_threat",
            "category": "vc_defense",
            "to_move": BLUE,
            # RED has (5,0)-(5,5) and (4,7)-(4,10), threatening bridge completion at (4,6)/(5,6)
            "red": [(5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5),
                    (4, 7), (4, 8), (4, 9), (4, 10)],
            "blue": [(0, 5), (1, 5), (2, 5), (7, 5), (8, 5), (9, 5)],
            "expected": [(4, 6), (5, 6), (3, 6), (6, 5), (6, 6)],
        },
    ]


def evaluate_suite(ai, out_path=None, suite="standard"):
    puzzles = _build_puzzles()
    if suite == "master":
        puzzles = puzzles + _build_master_extra_puzzles()
    results = []
    passed = 0
    for pz in puzzles:
        board = HexBoard()
        for q, r in pz["red"]:
            board.place(q, r, RED)
        for q, r in pz["blue"]:
            board.place(q, r, BLUE)
        if hasattr(ai, "reset_tree"):
            ai.reset_tree()
        started = time.perf_counter()
        move, reason = ai.choose_move(board, pz["to_move"])
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        ok = board.is_empty(*move)
        if "expected" in pz:
            ok = ok and (move in pz["expected"])
        if "forbidden" in pz:
            ok = ok and (move not in pz["forbidden"])
        if ok:
            passed += 1
        results.append({
            "id": pz["id"],
            "category": pz["category"],
            "move": cell_name(*move),
            "move_qr": list(move),
            "reason": reason,
            "elapsed_ms": round(elapsed_ms, 2),
            "passed": ok,
        })

    summary = {
        "total": len(puzzles),
        "passed": passed,
        "pass_rate": round(passed / max(1, len(puzzles)), 4),
        "avg_ms": round(sum(r["elapsed_ms"] for r in results) / max(1, len(results)), 2),
        "results": results,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run Hex tactical puzzle suite")
    parser.add_argument("--time-limit", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-nn", action="store_true")
    parser.add_argument("--engine", choices=("hybrid", "gpu"), default="hybrid")
    parser.add_argument("--model", default=None)
    parser.add_argument("--suite", choices=("standard", "master"), default="standard")
    parser.add_argument("--out", default=str(WORKSPACE_ROOT / "evaluation" / "puzzles" / "latest_tactical_results.json"))
    args = parser.parse_args(argv)

    if args.engine == "gpu":
        from ai.gpu_puct_ai import GPUPuctAI, PuctSearchConfig
        ai = GPUPuctAI(
            time_limit=args.time_limit,
            seed=20261219,
            model_path=args.model,
            config=PuctSearchConfig(batch_size=32, root_vc_ms=20.0),
            use_opening_book=False,
        )
    else:
        cfg = NativeSearchConfig()
        if hasattr(cfg, "num_threads"):
            cfg = NativeSearchConfig(num_threads=args.threads)
        ai = HybridAI(
            time_limit=args.time_limit,
            seed=20261219,
            use_neural_prior=not args.no_nn,
            native_config=cfg,
        )
    try:
        summary = evaluate_suite(ai, out_path=args.out, suite=args.suite)
    finally:
        ai.close()
    print(f"Tactical suite: {summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%), avg {summary['avg_ms']:.1f} ms")
    for r in summary["results"]:
        mark = "OK" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']:32s} -> {r['move']:>3s} ({r['elapsed_ms']:6.1f} ms) {r['reason']}")


if __name__ == "__main__":
    main()
