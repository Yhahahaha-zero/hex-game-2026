# -*- coding: utf-8 -*-
"""世界级 GPU-PUCT 引擎、C11 编码器、开局库、HexNetV7、领地热图与 GTP 竞技场测试。"""
import ctypes
import os
import random
import unittest
from unittest import mock

import numpy as np

from hex_board import BLUE, COLS, EMPTY, HexBoard, RED, ROWS, cell_name

TOTAL = ROWS * COLS
from ai.encode_v6 import encode_board_v6
from ai.gpu_puct_ai import GPUPuctAI, PuctSearchConfig, is_gpu_puct_available, load_puct_lib
from ai.opening_book import lookup_opening_move, should_swap_first_move
from tools.gtp_arena import _elo_diff, _has_bridge_connection, _wilson_ci
from tools.gtp_engine import gtp_to_qr, qr_to_gtp


class C11EncoderAndPuctCoreTest(unittest.TestCase):
    def test_c11_12plane_bit_exact_with_encode_v6(self):
        lib = load_puct_lib()
        if lib is None:
            self.skipTest("hex_puct_core.dll unavailable")
        rng = random.Random(20261219)
        boards = []
        players = []
        last_idxs = []
        # Include empty board, corners, edges, and random midgames for both RED & BLUE
        corner_board = HexBoard()
        corner_board.place(0, 0, RED)
        corner_board.place(10, 0, BLUE)
        corner_board.place(0, 10, RED)
        corner_board.place(10, 10, BLUE)
        boards.extend([HexBoard(), corner_board, corner_board.clone()])
        players.extend([RED, RED, BLUE])
        last_idxs.extend([-1, 10 * COLS + 10, 10 * COLS + 10])

        for _ in range(40):
            b = HexBoard()
            n_moves = rng.randint(1, 50)
            cells = rng.sample([(q, r) for r in range(ROWS) for q in range(COLS)], n_moves)
            cur = RED
            for q, r in cells:
                b.place(q, r, cur)
                cur = BLUE if cur == RED else RED
            boards.append(b)
            players.append(cur)
            lq, lr, _ = b.history[-1]
            last_idxs.append(lr * COLS + lq)

        n = len(boards)
        flat = np.zeros((n, TOTAL), dtype=np.uint8)
        for i, b in enumerate(boards):
            flat[i] = np.asarray(b.grid, dtype=np.uint8).reshape(TOTAL)
        pl = np.asarray(players, dtype=np.uint8)
        li = np.asarray(last_idxs, dtype=np.int32)
        out = np.zeros((n, 12, ROWS, COLS), dtype=np.float32)

        lib.hex_encode_batch_c(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            li.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            12,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        for i, (b, p) in enumerate(zip(boards, players)):
            ref = encode_board_v6(b, p)
            max_diff = float(np.max(np.abs(out[i] - ref)))
            self.assertEqual(max_diff, 0.0, f"mismatch at sample {i} (player={p})")

    def test_c11_16plane_bounds_and_last_move_plane(self):
        lib = load_puct_lib()
        if lib is None:
            self.skipTest("hex_puct_core.dll unavailable")
        b = HexBoard()
        b.place(5, 5, RED)
        b.place(6, 3, BLUE)
        flat = np.asarray(b.grid, dtype=np.uint8).reshape(1, TOTAL)
        pl = np.asarray([RED], dtype=np.uint8)
        li = np.asarray([3 * COLS + 6], dtype=np.int32)
        out = np.zeros((1, 16, ROWS, COLS), dtype=np.float32)
        lib.hex_encode_batch_c(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            li.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1,
            16,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        # Planes 12 & 13: 0-1 BFS connectivity potentials in (0, 1] for empty/own cells
        self.assertGreater(float(out[0, 12, 5, 5]), 0.0)
        self.assertGreater(float(out[0, 13, 3, 6]), 0.0)
        # Plane 14 is last move one-hot in canonical orientation (RED = identity)
        self.assertEqual(float(out[0, 14, 3, 6]), 1.0)
        self.assertEqual(float(out[0, 14].sum()), 1.0)
        # Plane 15 is game progress (2 / 121)
        self.assertAlmostEqual(float(out[0, 15, 0, 0]), 2.0 / 121.0, places=5)

        # Verify BLUE canonical transpose on Plane 14 (orig q=6, r=3 -> canon cr=6, cc=3)
        pl_b = np.asarray([BLUE], dtype=np.uint8)
        out_b = np.zeros((1, 16, ROWS, COLS), dtype=np.float32)
        lib.hex_encode_batch_c(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pl_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            li.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1,
            16,
            out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertEqual(float(out_b[0, 14, 6, 3]), 1.0)
        self.assertEqual(float(out_b[0, 14].sum()), 1.0)

    def test_puct_core_dag_reuse_and_pv(self):
        lib = load_puct_lib()
        if lib is None:
            self.skipTest("hex_puct_core.dll unavailable")
        handle = lib.hex_puct_create(ctypes.c_uint64(20261219), 50000, 150000)
        self.assertTrue(handle)
        try:
            b = HexBoard()
            b.place(5, 5, RED)
            flat = np.asarray(b.grid, dtype=np.uint8).reshape(TOTAL)
            cfg = PuctSearchConfig(batch_size=16, n_planes=12, use_hsearch_root=True)
            params = cfg.to_c()

            rc = lib.hex_puct_begin_search(
                handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint8(BLUE),
                ctypes.c_int32(5 * COLS + 5),
                ctypes.byref(params),
            )
            self.assertEqual(rc, 0)

            planes = np.zeros((16, 12, ROWS, COLS), dtype=np.float32)
            logits = np.zeros((16, TOTAL), dtype=np.float32)
            values = np.zeros((16,), dtype=np.float32)
            for _ in range(12):
                got = lib.hex_puct_collect_batch(
                    handle, 16, planes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                )
                self.assertGreater(got, 0)
                logits[:got] = 0.0
                values[:got] = 0.1
                lib.hex_puct_apply_batch(
                    handle,
                    got,
                    logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

            out_v = (ctypes.c_uint32 * TOTAL)()
            out_w = (ctypes.c_float * TOTAL)()
            out_p = (ctypes.c_uint8 * TOTAL)()
            out_pv = (ctypes.c_int32 * 16)()
            out_m = (ctypes.c_int32 * 10)()
            out_q = ctypes.c_float(0.5)
            lib.hex_puct_get_result(
                handle, out_v, out_w, out_p, out_pv, out_m, ctypes.byref(out_q)
            )
            self.assertGreater(int(out_m[0]), 50)
            self.assertGreaterEqual(int(out_pv[0]), 0)
            best_idx = int(out_pv[0])
            bq, br = best_idx % COLS, best_idx // COLS
            self.assertTrue(b.is_empty(bq, br))

            # Advance 1 ply along best move and verify DAG reuse > 0
            b.place(bq, br, BLUE)
            flat2 = np.asarray(b.grid, dtype=np.uint8).reshape(TOTAL)
            rc2 = lib.hex_puct_begin_search(
                handle,
                flat2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint8(RED),
                ctypes.c_int32(best_idx),
                ctypes.byref(params),
            )
            self.assertEqual(rc2, 0)
            lib.hex_puct_get_result(
                handle, out_v, out_w, out_p, out_pv, out_m, ctypes.byref(out_q)
            )
            self.assertGreater(int(out_m[2]), 0, "expected Zobrist DAG root reuse > 0")
        finally:
            lib.hex_puct_destroy(handle)

    def test_puct_core_dag_compaction_gc_and_abort_pending(self):
        lib = load_puct_lib()
        if lib is None:
            self.skipTest("hex_puct_core.dll unavailable")
        # Deliberately tight edge cap to trigger compact_dag_to_root (>67% edges)
        handle = lib.hex_puct_create(ctypes.c_uint64(20261219), 2000, 18000)
        self.assertTrue(handle)
        try:
            b = HexBoard()
            b.place(5, 5, RED)
            flat = np.asarray(b.grid, dtype=np.uint8).reshape(TOTAL)
            cfg = PuctSearchConfig(batch_size=16, n_planes=12, use_hsearch_root=False)
            params = cfg.to_c()

            self.assertEqual(
                lib.hex_puct_begin_search(
                    handle,
                    flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint8(BLUE),
                    ctypes.c_int32(5 * COLS + 5),
                    ctypes.byref(params),
                ),
                0,
            )
            planes = np.zeros((16, 12, ROWS, COLS), dtype=np.float32)
            logits = np.zeros((16, TOTAL), dtype=np.float32)
            values = np.zeros((16,), dtype=np.float32)
            # Fill >70% of 18,000 edges (~130 expanded nodes x ~118 edges)
            for _ in range(10):
                got = lib.hex_puct_collect_batch(
                    handle, 16, planes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                )
                if got <= 0:
                    break
                logits[:got] = 0.0
                values[:got] = 0.05
                lib.hex_puct_apply_batch(
                    handle,
                    got,
                    logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

            # Simulate an aborted GPU batch (collect WITHOUT apply), then begin_search 1 ply deeper
            lib.hex_puct_collect_batch(
                handle, 8, planes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )

            out_v = (ctypes.c_uint32 * TOTAL)()
            out_w = (ctypes.c_float * TOTAL)()
            out_p = (ctypes.c_uint8 * TOTAL)()
            out_pv = (ctypes.c_int32 * 16)()
            out_m = (ctypes.c_int32 * 10)()
            out_q = ctypes.c_float(0.5)
            lib.hex_puct_get_result(
                handle, out_v, out_w, out_p, out_pv, out_m, ctypes.byref(out_q)
            )
            best_idx = int(out_pv[0])
            self.assertGreaterEqual(best_idx, 0)
            bq, br = best_idx % COLS, best_idx // COLS

            # Advancing 1 ply triggers abort_pending_batch + compact_dag_to_root, preserving subtree!
            b.place(bq, br, BLUE)
            flat2 = np.asarray(b.grid, dtype=np.uint8).reshape(TOTAL)
            self.assertEqual(
                lib.hex_puct_begin_search(
                    handle,
                    flat2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint8(RED),
                    ctypes.c_int32(best_idx),
                    ctypes.byref(params),
                ),
                0,
            )
            lib.hex_puct_get_result(
                handle, out_v, out_w, out_p, out_pv, out_m, ctypes.byref(out_q)
            )
            self.assertGreater(int(out_m[2]), 0, "DAG GC compaction must preserve pondered subtree!")
            # Verify we can immediately keep collecting fresh batches after compaction
            got_after = lib.hex_puct_collect_batch(
                handle, 16, planes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            self.assertGreater(got_after, 0)
        finally:
            lib.hex_puct_destroy(handle)

    def test_puct_core_dual_slot_simultaneous_and_abort(self):
        lib = load_puct_lib()
        if lib is None:
            self.skipTest("hex_puct_core.dll unavailable")
        handle = lib.hex_puct_create(ctypes.c_uint64(20261219), 50000, 150000)
        self.assertTrue(handle)
        try:
            b = HexBoard()
            b.place(5, 5, RED)
            b.place(6, 3, BLUE)
            flat = np.asarray(b.grid, dtype=np.uint8).reshape(TOTAL)
            cfg = PuctSearchConfig(batch_size=32, n_planes=16, use_hsearch_root=False)
            params = cfg.to_c()

            self.assertEqual(
                lib.hex_puct_begin_search(
                    handle,
                    flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint8(RED),
                    ctypes.c_int32(3 * COLS + 6),
                    ctypes.byref(params),
                ),
                0,
            )
            p0 = np.zeros((32, 16, ROWS, COLS), dtype=np.float32)
            p1 = np.zeros((32, 16, ROWS, COLS), dtype=np.float32)
            logits = np.zeros((32, TOTAL), dtype=np.float32)
            values = np.full((32,), 0.1, dtype=np.float32)

            # Batch 0 expands root; while root is pending in slot 0, slot 1 returns 0 cleanly
            g0 = lib.hex_puct_collect_batch_slot(handle, 0, 32, p0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            self.assertEqual(g0, 1)
            g1_blocked = lib.hex_puct_collect_batch_slot(handle, 1, 32, p1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            self.assertEqual(g1_blocked, 0)
            lib.hex_puct_apply_batch_slot(
                handle, 0, g0,
                logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )

            # Now collect BOTH slot 0 and slot 1 simultaneously, then apply slot 0 and slot 1!
            for _ in range(4):
                g0 = lib.hex_puct_collect_batch_slot(handle, 0, 32, p0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                g1 = lib.hex_puct_collect_batch_slot(handle, 1, 32, p1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                self.assertGreater(g0, 0)
                self.assertGreater(g1, 0)
                lib.hex_puct_apply_batch_slot(
                    handle, 0, g0,
                    logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                lib.hex_puct_apply_batch_slot(
                    handle, 1, g1,
                    logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

            # Collect both slots and explicitly abort both cleanly
            g0 = lib.hex_puct_collect_batch_slot(handle, 0, 16, p0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            g1 = lib.hex_puct_collect_batch_slot(handle, 1, 16, p1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            self.assertGreater(g0, 0)
            self.assertGreater(g1, 0)
            lib.hex_puct_abort_pending(handle)

            out_v = (ctypes.c_uint32 * TOTAL)()
            out_w = (ctypes.c_float * TOTAL)()
            out_p = (ctypes.c_uint8 * TOTAL)()
            out_pv = (ctypes.c_int32 * 16)()
            out_m = (ctypes.c_int32 * 10)()
            out_q = ctypes.c_float(0.5)
            lib.hex_puct_get_result(handle, out_v, out_w, out_p, out_pv, out_m, ctypes.byref(out_q))
            self.assertGreater(int(out_m[0]), 100)
        finally:
            lib.hex_puct_destroy(handle)


class OpeningBookTest(unittest.TestCase):
    def test_center_and_180_symmetry(self):
        b0 = HexBoard()
        self.assertEqual(lookup_opening_move(b0, RED), (5, 5))

        b1 = HexBoard()
        b1.place(5, 5, RED)
        mv1 = lookup_opening_move(b1, BLUE)
        self.assertIsNotNone(mv1)
        self.assertTrue(b1.is_empty(*mv1))

        # 180-degree symmetric opening should map symmetrically
        b_a = HexBoard()
        b_a.place(5, 5, RED)
        b_a.place(6, 3, BLUE)
        mv_a = lookup_opening_move(b_a, RED)

        b_b = HexBoard()
        b_b.place(5, 5, RED)
        b_b.place(4, 7, BLUE)
        mv_b = lookup_opening_move(b_b, RED)
        self.assertEqual(mv_a, (10 - mv_b[0], 10 - mv_b[1]))

        # Ply-3 verified mainline & 180-degree mirror
        b_a.place(mv_a[0], mv_a[1], RED)
        b_b.place(mv_b[0], mv_b[1], RED)
        mv3_a = lookup_opening_move(b_a, BLUE)
        mv3_b = lookup_opening_move(b_b, BLUE)
        self.assertIsNotNone(mv3_a)
        self.assertTrue(b_a.is_empty(*mv3_a))
        self.assertEqual(mv3_a, (10 - mv3_b[0], 10 - mv3_b[1]))

        # Player-parity guard: must return None if player does not match move history parity
        self.assertIsNone(lookup_opening_move(b0, BLUE))
        self.assertIsNone(lookup_opening_move(b1, RED))
        self.assertIsNone(lookup_opening_move(b_a, RED))

    def test_swap_first_move_boundaries(self):
        self.assertTrue(should_swap_first_move(5, 5))
        self.assertFalse(should_swap_first_move(0, 0))
        self.assertFalse(should_swap_first_move(10, 10))
        self.assertFalse(should_swap_first_move(10, 0))
        self.assertFalse(should_swap_first_move(0, 10))
        with self.assertRaises(ValueError):
            should_swap_first_move(-1, 5)


class ModelV7AndGPUPuctTest(unittest.TestCase):
    def test_model_v7_forward_shapes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from ai.model_v7 import HexNetV7

        net = HexNetV7(channels=32, num_blocks=2, in_planes=16)
        net.eval()
        x = torch.zeros((2, 16, ROWS, COLS), dtype=torch.float32)
        with torch.no_grad():
            pol, val, own, opp, ml = net(x)
        self.assertEqual(tuple(pol.shape), (2, TOTAL))
        self.assertEqual(tuple(val.shape), (2,))
        self.assertEqual(tuple(own.shape), (2, TOTAL))
        self.assertEqual(tuple(opp.shape), (2, TOTAL))
        self.assertEqual(tuple(ml.shape), (2,))
        self.assertTrue(bool((val >= -1.0).all() and (val <= 1.0).all()))
        self.assertTrue(bool((ml >= 0.0).all()))

    def test_gpu_puct_fallback_when_lib_missing(self):
        with mock.patch("ai.gpu_puct_ai.load_puct_lib", return_value=None):
            ai = GPUPuctAI(time_limit=0.08, seed=7)
            try:
                self.assertFalse(ai.using_gpu_puct)
                b = HexBoard()
                b.place(5, 5, RED)
                mv, rsn = ai.choose_move(b, BLUE)
                self.assertTrue(b.is_empty(*mv))
                self.assertTrue(isinstance(rsn, str) and len(rsn) > 0)
            finally:
                ai.close()

    def test_gpu_puct_live_if_cuda_available(self):
        if not is_gpu_puct_available():
            self.skipTest("CUDA GPU not available in this interpreter")
        ai = GPUPuctAI(
            time_limit=0.18,
            seed=20261219,
            config=PuctSearchConfig(batch_size=64),
            use_opening_book=False,
        )
        try:
            self.assertTrue(ai.using_gpu_puct)
            self.assertTrue(ai._bundle["graph_runner"].enabled)
            b = HexBoard()
            b.place(5, 5, RED)
            b.place(6, 3, BLUE)
            b.place(4, 6, RED)
            mv, rsn = ai.choose_move(b, BLUE)
            self.assertTrue(b.is_empty(*mv))
            self.assertIsNotNone(ai.last_ownership)
            self.assertEqual(ai.last_ownership.shape, (ROWS, COLS))
            self.assertIsNotNone(ai.last_explanation)
            self.assertIn("pv_text", ai.last_explanation.metadata)
            self.assertGreater(ai.last_explanation.metadata["nps"], 1000)
        finally:
            ai.close()

        # Verify opening-book early-exit also refreshes last_ownership and root_win_rate
        ai_book = GPUPuctAI(
            time_limit=0.18,
            seed=20261219,
            config=PuctSearchConfig(batch_size=64),
            use_opening_book=True,
        )
        try:
            b1 = HexBoard()
            b1.place(5, 5, RED)
            mv_b, rsn_b = ai_book.choose_move(b1, BLUE)
            self.assertEqual(rsn_b, "开局库精选")
            self.assertTrue(b1.is_empty(*mv_b))
            self.assertIsNotNone(ai_book.last_ownership)
            self.assertEqual(ai_book.last_ownership.shape, (ROWS, COLS))
            self.assertIn("root_win_rate", ai_book.last_explanation.metadata)
        finally:
            ai_book.close()

    def test_model_v7_and_v6_fuse_eval_and_forward_search_exact(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from ai.model_v6 import HexNetV6
        from ai.model_v7 import HexNetV7

        torch.manual_seed(11)
        for cls, planes, ch, blk in ((HexNetV6, 12, 32, 3), (HexNetV7, 16, 32, 2)):
            m_ref = cls(channels=ch, num_blocks=blk, in_planes=planes)
            m_ref.train()
            x_warm = torch.randn(4, planes, ROWS, COLS)
            m_ref(x_warm)
            m_ref.eval()

            m_fus = cls(channels=ch, num_blocks=blk, in_planes=planes)
            m_fus.load_state_dict(m_ref.state_dict())
            m_fus.fuse_eval_layers()

            x = torch.randn(3, planes, ROWS, COLS)
            with torch.no_grad():
                o_ref = m_ref(x)
                o_fus = m_fus(x)
                ps, vs = m_fus.forward_search(x)
            self.assertLess(float((o_ref[0] - o_fus[0]).abs().max()), 1e-4)
            self.assertLess(float((o_ref[1] - o_fus[1]).abs().max()), 1e-4)
            self.assertLess(float((o_ref[2] - o_fus[2]).abs().max()), 1e-4)
            self.assertLess(float((o_fus[0] - ps).abs().max()), 1e-6)
            self.assertLess(float((o_fus[1] - vs).abs().max()), 1e-6)


class HeatmapAndArenaHelpersTest(unittest.TestCase):
    def test_board_renderer_ownership_overlay_headless(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        from ui.board_renderer import BOARD_W, WINDOW_H, BoardRenderer

        pygame.init()
        try:
            screen = pygame.Surface((BOARD_W, WINDOW_H))
            font = pygame.font.Font(None, 16)
            renderer = BoardRenderer(font, colorblind=False)
            b = HexBoard()
            b.place(5, 5, RED)
            b.place(6, 3, BLUE)
            own = np.linspace(0.0, 1.0, TOTAL, dtype=np.float32).reshape(ROWS, COLS)
            renderer.draw(screen, b, ownership=own)
            renderer.set_colorblind(True)
            renderer.draw(screen, b, ownership=own)
        finally:
            pygame.quit()

    def test_gtp_arena_helpers_and_coords(self):
        # Strictly verify GTP <-> (q, r) <-> external row-then-col (1A..11K)
        self.assertEqual(gtp_to_qr("a1"), (0, 0))
        self.assertEqual(cell_name(*gtp_to_qr("a1")), "1A")
        self.assertEqual(gtp_to_qr("k11"), (10, 10))
        self.assertEqual(cell_name(*gtp_to_qr("k11")), "11K")
        self.assertEqual(qr_to_gtp(5, 5), "f6")
        self.assertEqual(cell_name(5, 5), "6F")

        lo, hi = _wilson_ci(15, 20)
        self.assertGreater(lo, 50.0)
        self.assertLess(hi, 95.0)
        self.assertAlmostEqual(_elo_diff(0.75), 190.8, places=1)

        # Verify _has_bridge_connection detects 2-row edge bridge & stone-to-stone bridge accurately
        bb = HexBoard()
        # RED chain from row 1 (bridge to top via (5,0)+(6,0)) down to row 9 (bridge to bottom via (5,10)+(4,10))
        for r in range(1, 10):
            bb.place(5, r, RED)
        self.assertFalse(bb.has_won(RED))
        self.assertTrue(_has_bridge_connection(bb, RED))
        self.assertFalse(_has_bridge_connection(bb, BLUE))
        # Block one carrier of the top 2-row bridge -> no longer a guaranteed bridge connection
        bb.place(5, 0, BLUE)
        self.assertFalse(_has_bridge_connection(bb, RED))

        # Verify _model_cache_key changes when file mtime/size changes
        import tempfile
        from pathlib import Path
        from ai.gpu_puct_ai import _model_cache_key
        from tools.package_release import collect_release_files

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dummy.pt"
            p.write_bytes(b"v1")
            k1 = _model_cache_key(p)
            p.write_bytes(b"v2-longer")
            k2 = _model_cache_key(p)
            self.assertNotEqual(k1, k2)

        # Verify demo & archive release profiles include models/hex_model_v7.pt.sha256
        for prof in ("demo", "archive"):
            files = collect_release_files(prof)
            self.assertIn("models/hex_model_v7.pt.sha256", files)

    def test_gtp_undo_and_allow_swap_and_csv_value(self):
        import csv
        import tempfile
        from pathlib import Path
        from game_mode import GameMode
        from hex_engine import HexEngine
        from report_export import export_report_bundle
        from tools.gtp_engine import HexGTPSession

        sess = HexGTPSession(engine_name="basic", allow_swap=True)
        try:
            resp, _ = sess.handle_line("play b f6")
            self.assertTrue(resp.startswith("="))
            # Center 6F is strong -> allow_swap=True should return swap-pieces for BLUE
            resp2, _ = sess.handle_line("genmove w")
            self.assertEqual(resp2.strip(), "= swap-pieces")
            self.assertTrue(sess.swapped)

            # undo pops the swapped stone cleanly
            resp3, _ = sess.handle_line("undo")
            self.assertTrue(resp3.startswith("="))
            self.assertEqual(len(sess.board.history), 0)
            resp4, _ = sess.handle_line("undo")
            self.assertTrue(resp4.startswith("?"))
        finally:
            sess.close()

        # Verify report_export populates non-zero `value` from candidate `score`
        eng = HexEngine("玩家1", "AI")
        eng.play_move(5, 5, ms=10.0, reason="中心开局")
        with tempfile.TemporaryDirectory() as td:
            paths = export_report_bundle(
                eng,
                GameMode.HUMAN_RED_VS_AI,
                {"玩家1": "玩家1", "玩家2": "AI"},
                search_stats=({"move": (5, 5), "visits": 1200, "score": 0.642},),
                output_dir=Path(td),
            )
            with open(paths["mcts_csv"], encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["value"]), 0.642, places=3)

    def test_hexconv2d_eval_mask_fusion_exact(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from ai.model_v6 import HexConv2d

        torch.manual_seed(7)
        conv = HexConv2d(8, 8, bias=False)
        conv.eval()
        x = torch.randn(2, 8, ROWS, COLS)
        with torch.no_grad():
            y_ref = conv(x).clone()
        conv.fuse_hex_mask_for_eval()
        with torch.no_grad():
            y_fused = conv(x)
        self.assertLess(float((y_ref - y_fused).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
