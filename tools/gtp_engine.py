# -*- coding: utf-8 -*-
"""Standard Hex Text Protocol (GTP/HTP v2) CLI bridge for external engine matches.

Coordinate boundary:
- External GTP/MoHex commands use lowercase column-then-row tokens ``a1``..``k11``
  (top-left ``a1`` -> internal ``(q=0, r=0)``, matching ``board[r][q]``).
- Project-native display/log outputs remain strictly row-then-column ``1A``..``11K``
  via ``hex_board.cell_name(q, r)``.
"""
import argparse
import re
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hex_board import BLUE, COLS, EMPTY, RED, ROWS, HexBoard, cell_name  # noqa: E402
from hex_ai import BasicAI  # noqa: E402
from ai.hybrid_ai import HybridAI  # noqa: E402
from ai.strategic_ai import StrategicAI  # noqa: E402

_GTP_COORD_RE = re.compile(r"^([a-kA-K])(1[01]|[1-9])$")

SUPPORTED_COMMANDS = (
    "protocol_version",
    "name",
    "version",
    "known_command",
    "list_commands",
    "boardsize",
    "clear_board",
    "play",
    "undo",
    "genmove",
    "reg_genmove",
    "showboard",
    "swap-pieces",
    "time_settings",
    "time_left",
    "hexgui-analyze_commands",
    "quit",
)


def gtp_to_qr(token):
    """Parse external GTP coordinate (e.g. ``f6``) into internal ``(q, r)``."""
    match = _GTP_COORD_RE.fullmatch(str(token).strip())
    if not match:
        return None
    q = ord(match.group(1).lower()) - ord("a")
    r = int(match.group(2)) - 1
    if 0 <= q < COLS and 0 <= r < ROWS:
        return (q, r)
    return None


def qr_to_gtp(q, r):
    """Format internal ``(q, r)`` into standard lowercase GTP coordinate ``a1``..``k11``."""
    if not (0 <= q < COLS and 0 <= r < ROWS):
        raise ValueError(f"coordinate out of range: {(q, r)!r}")
    return f"{chr(ord('a') + q)}{r + 1}"


def parse_color(token):
    """Map GTP color tokens (``b/black/red/r`` or ``w/white/blue``) to ``RED``/``BLUE``.

    In standard Hex GTP (MoHex / Benzene):
    - ``black`` / ``b`` moves first and connects top-bottom -> project ``RED`` (1).
    - ``white`` / ``w`` moves second and connects left-right -> project ``BLUE`` (2).
    Explicit ``red``/``r`` and ``blue`` tokens are also accepted.
    """
    low = str(token).strip().lower()
    if low in ("b", "black", "r", "red", "1"):
        return RED
    if low in ("w", "white", "blue", "2"):
        return BLUE
    return None


def format_board(board):
    lines = ["   " + " ".join(chr(ord("A") + q) for q in range(COLS))]
    for r in range(ROWS):
        indent = " " * r
        row_cells = []
        for q in range(COLS):
            v = board.grid[r][q]
            row_cells.append("R" if v == RED else ("B" if v == BLUE else "."))
        lines.append(f"{indent}{r + 1:2d} " + " ".join(row_cells) + f" {r + 1}")
    lines.append(" " * (ROWS + 2) + " ".join(chr(ord("A") + q) for q in range(COLS)))
    return "\n".join(lines)


def build_engine(engine_name="hybrid", time_limit=0.20, seed=None,
                 use_neural_prior=True, threads=0, candidate_limit=52,
                 use_hsearch=True, use_inferior=True, prior_backend="auto",
                 vc_time_ms=10.0, use_shared_tree=True, model_path=None,
                 adaptive_time=False, max_time_limit=8.0, use_opening_book=True):
    name = str(engine_name).strip().lower()
    if name == "basic":
        return BasicAI()
    if name == "strategic":
        return StrategicAI()
    if name == "gpu":
        from ai.gpu_puct_ai import GPUPuctAI, PuctSearchConfig
        return GPUPuctAI(
            time_limit=time_limit,
            seed=seed,
            model_path=model_path,
            config=PuctSearchConfig(batch_size=64, root_vc_ms=float(vc_time_ms)),
            adaptive_time=bool(adaptive_time),
            max_time_limit=float(max_time_limit),
            use_opening_book=bool(use_opening_book),
        )
    if name == "neural":
        from ai.neural_ai import NeuralMCTSAI
        return NeuralMCTSAI(time_limit=time_limit, seed=seed)
    from ai.native_mcts import NativeSearchConfig
    cfg = NativeSearchConfig(
        num_threads=int(threads),
        use_hsearch_vc=bool(use_hsearch),
        use_inferior_fill=bool(use_inferior),
        vc_time_ms=float(vc_time_ms),
        use_shared_tree=bool(use_shared_tree),
    ) if _supports_v2_cfg() else NativeSearchConfig()
    return HybridAI(
        time_limit=time_limit,
        seed=seed,
        candidate_limit=candidate_limit,
        use_neural_prior=use_neural_prior,
        native_config=cfg,
        prior_backend=prior_backend,
    )


def _supports_v2_cfg():
    from ai.native_mcts import NativeSearchConfig
    return hasattr(NativeSearchConfig(), "num_threads")


class HexGTPSession:
    """Stateful GTP/HTP session wrapping a HexBoard and an AI engine."""

    def __init__(self, ai=None, engine_name="hybrid", time_limit=0.20,
                 seed=20261219, use_neural_prior=True, threads=0,
                 candidate_limit=52, use_hsearch=True, use_inferior=True,
                 prior_backend="auto", vc_time_ms=10.0, use_shared_tree=True,
                 model_path=None, allow_swap=False, adaptive_time=False,
                 max_time_limit=8.0, use_opening_book=True):
        self.board = HexBoard()
        self.engine_name = engine_name
        self.default_time_limit = float(time_limit)
        self.allow_swap = bool(allow_swap)
        self.ai = ai if ai is not None else build_engine(
            engine_name=engine_name,
            time_limit=time_limit,
            seed=seed,
            use_neural_prior=use_neural_prior,
            threads=threads,
            candidate_limit=candidate_limit,
            use_hsearch=use_hsearch,
            use_inferior=use_inferior,
            prior_backend=prior_backend,
            vc_time_ms=vc_time_ms,
            use_shared_tree=use_shared_tree,
            model_path=model_path,
            adaptive_time=adaptive_time,
            max_time_limit=max_time_limit,
            use_opening_book=use_opening_book,
        )
        self.swapped = False
        self.main_time = 0.0
        self.time_left = {RED: None, BLUE: None}
        self._last_info = ""

    def close(self):
        if hasattr(self.ai, "close"):
            self.ai.close()

    def _reset_board(self):
        self.board = HexBoard()
        self.swapped = False
        if hasattr(self.ai, "reset_tree"):
            self.ai.reset_tree()

    def _undo_move(self):
        if not self.board.history:
            return False
        kept = list(self.board.history[:-1])
        new_board = HexBoard()
        for q, r, clr in kept:
            new_board.place(q, r, clr)
        self.board = new_board
        if not kept:
            self.swapped = False
        if hasattr(self.ai, "reset_tree"):
            self.ai.reset_tree()
        return True

    def _swap_board(self):
        if len(self.board.history) != 1:
            return False
        q, r, color = self.board.history[0]
        new_board = HexBoard()
        other = BLUE if color == RED else RED
        # Standard Hex swap mirrors (q, r) across the main diagonal -> (r, q)
        new_board.place(r, q, other)
        self.board = new_board
        self.swapped = True
        if hasattr(self.ai, "reset_tree"):
            self.ai.reset_tree()
        return True

    def _allocate_time(self, color):
        left = self.time_left.get(color)
        if left is None or left <= 0:
            return self.default_time_limit
        empties = len(self.board.legal_moves())
        moves_remaining = max(6.0, empties * 0.45)
        return max(0.08, min(self.default_time_limit, left / moves_remaining))

    def handle_line(self, raw_line):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            return None, False

        parts = line.split()
        cmd_id = ""
        if parts[0].isdigit():
            cmd_id = parts[0]
            parts = parts[1:]
        if not parts:
            return None, False

        cmd = parts[0].lower()
        args = parts[1:]

        def ok(msg=""):
            prefix = f"={cmd_id}"
            return (f"{prefix} {msg}\n\n" if msg else f"{prefix}\n\n"), False

        def err(msg):
            return f"?{cmd_id} {msg}\n\n", False

        if cmd == "protocol_version":
            return ok("2")
        if cmd == "name":
            return ok(f"HexGame2026-{self.engine_name}")
        if cmd == "version":
            return ok("4.2.0")
        if cmd == "known_command":
            if len(args) != 1:
                return err("syntax error")
            return ok("true" if args[0].lower() in SUPPORTED_COMMANDS else "false")
        if cmd == "list_commands":
            return ok("\n".join(SUPPORTED_COMMANDS))
        if cmd == "boardsize":
            if len(args) != 1:
                return err("syntax error")
            try:
                sz = int(args[0])
            except ValueError:
                return err("syntax error")
            if sz != ROWS:
                return err("unacceptable size")
            self._reset_board()
            return ok()
        if cmd == "clear_board":
            self._reset_board()
            return ok()
        if cmd == "swap-pieces":
            if not self._swap_board():
                return err("cannot swap")
            return ok()
        if cmd == "undo":
            if not self._undo_move():
                return err("cannot undo")
            return ok()
        if cmd == "showboard":
            return ok("\n" + format_board(self.board))
        if cmd == "time_settings":
            if len(args) < 1:
                return err("syntax error")
            try:
                self.main_time = float(args[0])
                self.time_left = {RED: self.main_time, BLUE: self.main_time}
            except ValueError:
                return err("syntax error")
            return ok()
        if cmd == "time_left":
            if len(args) < 2:
                return err("syntax error")
            color = parse_color(args[0])
            if color is None:
                return err("invalid color")
            try:
                self.time_left[color] = float(args[1])
            except ValueError:
                return err("syntax error")
            return ok()
        if cmd == "hexgui-analyze_commands":
            return ok("")
        if cmd == "play":
            if len(args) != 2:
                return err("syntax error")
            color = parse_color(args[0])
            if color is None:
                return err("invalid color")
            if args[1].lower() == "swap-pieces":
                if not self._swap_board():
                    return err("cannot swap")
                return ok()
            if args[1].lower() == "resign":
                return ok()
            coord = gtp_to_qr(args[1])
            if coord is None:
                return err("invalid coordinate")
            q, r = coord
            if not self.board.is_empty(q, r):
                return err("illegal move")
            if self.board.has_won(RED) or self.board.has_won(BLUE):
                return err("game over")
            self.board.place(q, r, color)
            return ok()
        if cmd in ("genmove", "reg_genmove"):
            if len(args) != 1:
                return err("syntax error")
            color = parse_color(args[0])
            if color is None:
                return err("invalid color")
            if self.board.has_won(RED) or self.board.has_won(BLUE):
                return ok("resign")
            if not self.board.legal_moves():
                return ok("resign")
            if (self.allow_swap and not self.swapped and color == BLUE
                    and len(self.board.history) == 1):
                from ai.opening_book import should_swap_first_move
                fq, fr, _ = self.board.history[0]
                if should_swap_first_move(fq, fr):
                    if cmd == "genmove":
                        self._swap_board()
                    self._last_info = f"swap-pieces (after {cell_name(fq, fr)})"
                    return ok("swap-pieces")
            old_limit = getattr(self.ai, "time_limit", None)
            try:
                if old_limit is not None and self.time_left.get(color) is not None:
                    self.ai.time_limit = self._allocate_time(color)
                move, reason = self.ai.choose_move(self.board, color)
            finally:
                if old_limit is not None:
                    self.ai.time_limit = old_limit
            q, r = move
            self._last_info = f"{cell_name(q, r)} ({reason})"
            if cmd == "genmove":
                self.board.place(q, r, color)
            return ok(qr_to_gtp(q, r))
        if cmd == "quit":
            return (f"={cmd_id}\n\n"), True
        return err("unknown command")


def main(argv=None):
    parser = argparse.ArgumentParser(description="HexGame2026 GTP/HTP bridge")
    parser.add_argument("--engine", default="hybrid", choices=("hybrid", "gpu", "strategic", "basic", "neural"))
    parser.add_argument("--time-limit", type=float, default=0.50)
    parser.add_argument("--threads", type=int, default=0, help="0=auto optimal threads")
    parser.add_argument("--candidate-limit", type=int, default=56)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--no-nn", action="store_true")
    parser.add_argument("--no-hsearch", action="store_true")
    parser.add_argument("--no-inferior", action="store_true")
    parser.add_argument("--pro", action="store_true", help="No-clock tournament preset (GPU: 3-8s adaptive; CPU: 2.0s 12t)")
    parser.add_argument("--prior-backend", default="auto", choices=("auto", "v5", "v6"))
    parser.add_argument("--model", default=None, help="Optional checkpoint path for --engine gpu")
    parser.add_argument("--allow-swap", action="store_true", help="Enable Pie rule swap-pieces on ply 1 for BLUE")
    parser.add_argument("--adaptive", action="store_true", help="Enable adaptive time extension for --engine gpu")
    parser.add_argument("--no-book", action="store_true", help="Disable opening book for pure search matches")
    args = parser.parse_args(argv)

    is_gpu = args.engine == "gpu"
    time_limit = (3.0 if is_gpu else 2.0) if args.pro else args.time_limit
    adaptive_time = bool(args.adaptive or (is_gpu and args.pro))
    threads = 12 if (args.pro and args.threads == 0) else args.threads
    cand_limit = 60 if args.pro else args.candidate_limit
    vc_ms = 25.0 if args.pro else 10.0

    session = HexGTPSession(
        engine_name=args.engine,
        time_limit=time_limit,
        seed=args.seed,
        use_neural_prior=not args.no_nn,
        threads=threads,
        candidate_limit=cand_limit,
        use_hsearch=not args.no_hsearch,
        use_inferior=not args.no_inferior,
        prior_backend=args.prior_backend,
        vc_time_ms=vc_ms,
        use_shared_tree=True,
        model_path=args.model,
        allow_swap=args.allow_swap,
        adaptive_time=adaptive_time,
        max_time_limit=8.0,
        use_opening_book=not args.no_book,
    )
    try:
        for raw in sys.stdin:
            resp, should_quit = session.handle_line(raw)
            if resp is not None:
                sys.stdout.write(resp)
                sys.stdout.flush()
            if should_quit:
                break
    finally:
        session.close()


if __name__ == "__main__":
    main()
