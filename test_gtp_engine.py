# -*- coding: utf-8 -*-
"""Unit tests for the external GTP/HTP bridge coordinate and protocol contracts."""
import unittest

from hex_board import BLUE, RED, cell_name
from tools.gtp_engine import HexGTPSession, gtp_to_qr, parse_color, qr_to_gtp


class GTPEngineTest(unittest.TestCase):
    def test_coordinate_roundtrip_and_isolation(self):
        self.assertEqual(gtp_to_qr("a1"), (0, 0))
        self.assertEqual(gtp_to_qr("f6"), (5, 5))
        self.assertEqual(gtp_to_qr("K11"), (10, 10))
        self.assertEqual(gtp_to_qr("h4"), (7, 3))
        self.assertEqual(qr_to_gtp(7, 3), "h4")
        # Project-native row-then-column format stays distinct and exact
        self.assertEqual(cell_name(7, 3), "4H")
        self.assertIsNone(gtp_to_qr("l1"))
        self.assertIsNone(gtp_to_qr("a12"))
        self.assertIsNone(gtp_to_qr("6f"))

    def test_color_mapping(self):
        self.assertEqual(parse_color("black"), RED)
        self.assertEqual(parse_color("b"), RED)
        self.assertEqual(parse_color("red"), RED)
        self.assertEqual(parse_color("white"), BLUE)
        self.assertEqual(parse_color("w"), BLUE)
        self.assertEqual(parse_color("blue"), BLUE)
        self.assertIsNone(parse_color("green"))

    def test_protocol_play_swap_genmove_and_quit(self):
        session = HexGTPSession(engine_name="basic", time_limit=0.08, seed=7)
        try:
            resp, quit_now = session.handle_line("1 protocol_version")
            self.assertEqual(resp, "=1 2\n\n")
            self.assertFalse(quit_now)

            resp, _ = session.handle_line("boardsize 11")
            self.assertEqual(resp, "=\n\n")

            resp, _ = session.handle_line("boardsize 9")
            self.assertTrue(resp.startswith("? "))

            resp, _ = session.handle_line("play black f6")
            self.assertEqual(resp, "=\n\n")
            self.assertFalse(session.board.is_empty(5, 5))

            resp, _ = session.handle_line("play black c4")
            self.assertEqual(resp, "=\n\n")
            resp, _ = session.handle_line("clear_board")
            self.assertEqual(resp, "=\n\n")

            resp, _ = session.handle_line("play black c4")
            self.assertEqual(resp, "=\n\n")
            resp, _ = session.handle_line("swap-pieces")
            self.assertEqual(resp, "=\n\n")
            # Swap mirrors (2,3) -> (3,2) as BLUE
            self.assertEqual(session.board.grid[2][3], BLUE)
            self.assertTrue(session.board.is_empty(2, 3))

            resp, _ = session.handle_line("genmove black")
            self.assertTrue(resp.startswith("= "))
            coord = gtp_to_qr(resp[2:].strip())
            self.assertIsNotNone(coord)

            resp, quit_now = session.handle_line("99 quit")
            self.assertEqual(resp, "=99\n\n")
            self.assertTrue(quit_now)
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
