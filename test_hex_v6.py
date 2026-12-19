# -*- coding: utf-8 -*-
"""Unit tests for HexNetV6 encoder/model contracts and C11 H-Search VC solver."""
import unittest
import numpy as np

from hex_board import BLUE, RED, HexBoard
from ai.encode_v6 import (
    NUM_PLANES_V6,
    canonical_idx_to_move,
    canonicalize_grid,
    encode_board_v6,
    flip_180_canonical,
    move_to_canonical_idx,
)
from ai.native_mcts import NativeMCTSEngine, is_native_available


class HexV6AndHSearchTest(unittest.TestCase):
    def test_canonical_roundtrip_and_blue_orientation(self):
        for player in (RED, BLUE):
            for r in range(11):
                for q in range(11):
                    idx = move_to_canonical_idx(q, r, player)
                    self.assertEqual(canonical_idx_to_move(idx, player), (q, r))

        b = HexBoard()
        b.place(2, 0, BLUE)  # row=0, col=2 -> canonical for BLUE: row=2, col=0 (self=1)
        b.place(5, 7, RED)   # row=7, col=5 -> canonical for BLUE: row=5, col=7 (opp=2)
        canon_blue = canonicalize_grid(b.grid, BLUE)
        self.assertEqual(int(canon_blue[2, 0]), 1)
        self.assertEqual(int(canon_blue[5, 7]), 2)

        enc = encode_board_v6(b, BLUE)
        self.assertEqual(enc.shape, (NUM_PLANES_V6, 11, 11))
        # In BLUE's canonical frame, self connects top-bottom (plane 0) and opp left-right (plane 1)
        self.assertEqual(float(enc[0, 2, 0]), 1.0)
        self.assertEqual(float(enc[1, 5, 7]), 1.0)
        self.assertEqual(float(enc[10, 0, 0]), 0.0)  # BLUE is second player

    def test_flip_180_symmetry(self):
        canon = np.zeros((11, 11), dtype=np.int8)
        canon[1, 3] = 1
        pol = np.zeros(121, dtype=np.float32)
        pol[1 * 11 + 3] = 1.0
        own = np.zeros(121, dtype=np.float32)
        own[1 * 11 + 3] = 1.0
        cf, pf, of = flip_180_canonical(canon, pol, own)
        self.assertEqual(int(cf[9, 7]), 1)
        self.assertEqual(float(pf[9 * 11 + 7]), 1.0)
        self.assertEqual(float(of[9 * 11 + 7]), 1.0)

    def test_model_v6_forward_and_hex_mask(self):
        try:
            import torch
            from ai.model_v6 import HexNetV6
        except ImportError:
            self.skipTest("torch unavailable")
        model = HexNetV6(channels=32, num_blocks=3)
        self.assertEqual(float(model.stem_conv.hex_mask[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(model.stem_conv.hex_mask[0, 0, 2, 2]), 0.0)
        self.assertEqual(float(model.stem_conv.hex_mask[0, 0, 0, 2]), 1.0)
        self.assertEqual(float(model.stem_conv.hex_mask[0, 0, 2, 0]), 1.0)
        x = torch.randn(2, NUM_PLANES_V6, 11, 11)
        pol, val, own = model(x)
        self.assertEqual(tuple(pol.shape), (2, 121))
        self.assertEqual(tuple(val.shape), (2,))
        self.assertEqual(tuple(own.shape), (2, 121))

    def test_c11_hsearch_vc_chain_and_corners(self):
        if not is_native_available():
            self.skipTest("native DLL unavailable")
        eng = NativeMCTSEngine(seed=1)
        try:
            # Multi-bridge chain for RED:
            # (5,0)-(5,1) -> bridge {(4,2),(5,2)} -> (4,3)-(4,4) -> bridge {(3,5),(4,5)}
            # -> (3,6)-(3,7)-(3,8)-(3,9) -> 2-row edge bridge {(2,10),(3,10)}
            b = HexBoard()
            for q, r in ((5, 0), (5, 1), (4, 3), (4, 4), (3, 6), (3, 7), (3, 8), (3, 9)):
                b.place(q, r, RED)
            for q, r in ((0, 5), (1, 5), (8, 5), (9, 5)):
                b.place(q, r, BLUE)
            res = eng.vc_query(b, RED, time_limit_ms=30.0)
            self.assertTrue(res["self_vc_win"], f"expected VC win for RED chain: {res}")

            # Corners must NEVER be marked dead
            b2 = HexBoard()
            b2.place(1, 0, RED); b2.place(0, 1, RED); b2.place(1, 1, RED)
            res2 = eng.vc_query(b2, BLUE, time_limit_ms=10.0)
            self.assertNotIn((0, 0), res2["dead_cells"])

            # Dead interior cell surrounded by 4 RED stones must be flagged dead
            b3 = HexBoard()
            for q, r in ((5, 4), (6, 4), (6, 5), (5, 6)):
                b3.place(q, r, RED)
            res3 = eng.vc_query(b3, BLUE, time_limit_ms=10.0)
            self.assertIn((5, 5), res3["dead_cells"])
        finally:
            eng.close()

    def test_v6_onnx_children_value_lookahead(self):
        from ai.prior_v6 import DEFAULT_V6_ONNX, get_v6_onnx_session, predict_v6_children_values

        if not DEFAULT_V6_ONNX.is_file() or get_v6_onnx_session() is None:
            self.skipTest("HexNetV6 ONNX runtime unavailable")
        b = HexBoard()
        b.place(5, 5, RED)
        b.place(5, 4, BLUE)
        vals = predict_v6_children_values(b, RED, [(4, 6), (6, 4), (0, 0)])
        self.assertEqual(set(vals.keys()), {(4, 6), (6, 4), (0, 0)})
        for v in vals.values():
            self.assertGreaterEqual(v, 0.02)
            self.assertLessEqual(v, 0.98)


if __name__ == "__main__":
    unittest.main()
