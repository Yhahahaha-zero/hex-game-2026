# -*- coding: utf-8 -*-
"""Two-engine GTP/HTP match referee with paired openings and Elo/CI reporting.

Allows benchmarking HexGame2026 directly against external open-source Hex engines
(e.g. MoHex 2.0, Benzene, KataHex, Hexy) or comparing two internal engine configs.
All reports are written under ``evaluation/external_elo/``.
"""
import argparse
import json
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hex_board import BLUE, COLS, EMPTY, RED, ROWS, HexBoard, cell_name  # noqa: E402
from tools.gtp_engine import gtp_to_qr, qr_to_gtp  # noqa: E402


def _has_bridge_connection(board, color):
    """Exact disjoint-carrier bridge-chain connection check matching KataHex includeJumpConnection."""
    # Canonical orientation: self=1 connects top (r=0) to bottom (r=ROWS-1), opp=2 blocks
    buf = [0] * (ROWS * COLS)
    if color == RED:
        for r in range(ROWS):
            for c in range(COLS):
                v = board.grid[r][c]
                buf[r * COLS + c] = 1 if v == RED else (2 if v == BLUE else 0)
    else:
        for r in range(ROWS):
            for c in range(COLS):
                v = board.grid[c][r]
                buf[r * COLS + c] = 1 if v == BLUE else (2 if v == RED else 0)

    # Mark bottom-edge and bottom 2nd-row bridge targets as 4
    for c in range(COLS):
        if buf[(ROWS - 1) * COLS + c] == 1:
            buf[(ROWS - 1) * COLS + c] = 4
    for c in range(1, COLS):
        if (buf[(ROWS - 2) * COLS + c] == 1
                and buf[(ROWS - 1) * COLS + c] == 0
                and buf[(ROWS - 1) * COLS + c - 1] == 0):
            buf[(ROWS - 2) * COLS + c] = 4

    dxs = (0, 1, 1, 0, -1, -1, 0)
    dys = (-1, -1, 0, 1, 1, 0, -1)
    dxs2 = (1, 2, 1, -1, -2, -1)
    dys2 = (-2, -1, 1, 2, 1, -1)

    def _get(x, y):
        if x < 0 or x >= COLS or y < 0 or y >= ROWS:
            return 2
        return buf[y * COLS + x]

    def _dfs(x0, y0):
        buf[y0 * COLS + x0] = 3
        for d in range(6):
            nx, ny = x0 + dxs[d], y0 + dys[d]
            val = _get(nx, ny)
            if val == 4:
                return True
            if val == 1 and _dfs(nx, ny):
                return True
        for d in range(6):
            nx, ny = x0 + dxs2[d], y0 + dys2[d]
            val = _get(nx, ny)
            if val in (1, 4):
                c1x, c1y = x0 + dxs[d], y0 + dys[d]
                c2x, c2y = x0 + dxs[d + 1], y0 + dys[d + 1]
                if _get(c1x, c1y) == 0 and _get(c2x, c2y) == 0:
                    if val == 4:
                        return True
                    buf[c1y * COLS + c1x] = 2
                    buf[c2y * COLS + c2x] = 2
                    if _dfs(nx, ny):
                        return True
                    buf[c1y * COLS + c1x] = 0
                    buf[c2y * COLS + c2x] = 0
        return False

    for c in range(COLS):
        if buf[c] == 1 and _dfs(c, 0):
            return True
    for c in range(COLS - 1):
        if buf[COLS + c] == 1 and buf[c] == 0 and buf[c + 1] == 0 and _dfs(c, 1):
            return True
    return False


def _wilson_ci(wins, n):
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
        return -600.0
    if win_rate >= 0.999:
        return 600.0
    return round(400.0 * math.log10(win_rate / (1.0 - win_rate)), 1)


DEFAULT_OPENINGS_GTP = (
    ("f6", "f5"),
    ("f6", "g5"),
    ("f6", "e7"),
    ("f6", "g4"),
    ("f6", "e6"),
    ("f6", "d8"),
    ("f6", "h5"),
    ("f6", "f7"),
    ("e6", "f6"),
    ("g6", "f6"),
    ("f5", "f6"),
    ("f7", "f6"),
    ("e7", "f6"),
    ("g5", "f6"),
    ("f6", "h4"),
    ("f6", "d7"),
    ("f6", "g6"),
    ("f6", "e5"),
    ("e6", "g5"),
    ("g6", "e7"),
    ("f5", "e7"),
    ("f7", "g5"),
    ("e7", "g5"),
    ("g5", "e7"),
    ("d7", "h5"),
)


class GTPSubprocess:
    """Thin synchronous GTP v2 client for a subprocess engine."""

    def __init__(self, cmd, label="engine", timeout_sec=60.0):
        self.cmd = shlex.split(cmd, posix=False) if isinstance(cmd, str) else list(cmd)
        self.label = label
        self.timeout_sec = float(timeout_sec)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=str(WORKSPACE_ROOT),
        )

    def send(self, command):
        if self.proc.poll() is not None:
            raise RuntimeError(f"{self.label} exited unexpectedly (rc={self.proc.returncode})")
        self.proc.stdin.write(command.strip() + "\n")
        self.proc.stdin.flush()
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"{self.label} closed stdout on command: {command!r}")
            stripped = line.rstrip("\r\n")
            if stripped == "":
                if lines:
                    break
                continue
            lines.append(stripped)
        first = lines[0]
        body = "\n".join([first[1:].strip()] + lines[1:]).strip()
        if first.startswith("="):
            return True, body
        if first.startswith("?"):
            return False, body
        raise RuntimeError(f"{self.label} malformed GTP response: {lines!r}")

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def run_gtp_match(cmd_a, cmd_b, *, name_a="EngineA", name_b="EngineB",
                  pairs=10, out_path=None, verbose=True):
    eng_a = GTPSubprocess(cmd_a, label=name_a)
    eng_b = GTPSubprocess(cmd_b, label=name_b)
    t0 = time.perf_counter()
    wins_a = red_a = blue_a = 0
    illegal_a = illegal_b = 0
    total_moves = 0
    times_a = []
    times_b = []
    game_logs = []

    try:
        for e in (eng_a, eng_b):
            ok, _ = e.send("boardsize 11")
            if not ok:
                raise RuntimeError(f"{e.label} rejected boardsize 11")

        for p_idx in range(pairs):
            opening = DEFAULT_OPENINGS_GTP[p_idx % len(DEFAULT_OPENINGS_GTP)]
            for swap in (0, 1):
                board = HexBoard()
                for e in (eng_a, eng_b):
                    e.send("clear_board")
                red_e = eng_a if swap == 0 else eng_b
                blue_e = eng_b if swap == 0 else eng_a
                cur = RED
                moves_notation = []
                for tok in opening:
                    q, r = gtp_to_qr(tok)
                    gtp_clr = "black" if cur == RED else "white"
                    board.place(q, r, cur)
                    red_e.send(f"play {gtp_clr} {tok}")
                    blue_e.send(f"play {gtp_clr} {tok}")
                    moves_notation.append(cell_name(q, r))
                    cur = BLUE if cur == RED else RED

                winner = None
                forfeit_reason = None
                while not board.has_won(RED) and not board.has_won(BLUE):
                    active = red_e if cur == RED else blue_e
                    other = blue_e if cur == RED else red_e
                    gtp_clr = "black" if cur == RED else "white"
                    ts = time.perf_counter()
                    ok, reply = active.send(f"genmove {gtp_clr}")
                    dt_ms = (time.perf_counter() - ts) * 1000.0
                    if active is eng_a:
                        times_a.append(dt_ms)
                    else:
                        times_b.append(dt_ms)
                    if not ok or reply.lower() == "resign":
                        winner = BLUE if cur == RED else RED
                        forfeit_reason = f"{active.label}: {reply}"
                        break
                    if reply.lower() == "pass":
                        opp = BLUE if cur == RED else RED
                        if _has_bridge_connection(board, cur):
                            winner = cur
                            forfeit_reason = f"{active.label}: bridge-vc-win"
                        elif _has_bridge_connection(board, opp):
                            winner = opp
                            forfeit_reason = f"{active.label}: pass-concede"
                        else:
                            if active is eng_a:
                                illegal_a += 1
                            else:
                                illegal_b += 1
                            winner = opp
                            forfeit_reason = f"{active.label} illegal: pass"
                        break
                    coord = gtp_to_qr(reply)
                    if coord is None or not board.is_empty(*coord):
                        if active is eng_a:
                            illegal_a += 1
                        else:
                            illegal_b += 1
                        winner = BLUE if cur == RED else RED
                        forfeit_reason = f"{active.label} illegal: {reply}"
                        break
                    board.place(coord[0], coord[1], cur)
                    other.send(f"play {gtp_clr} {qr_to_gtp(*coord)}")
                    moves_notation.append(cell_name(*coord))
                    total_moves += 1
                    cur = BLUE if cur == RED else RED

                if winner is None:
                    winner = RED if board.has_won(RED) else BLUE
                a_color = RED if swap == 0 else BLUE
                a_won = (winner == a_color)
                if a_won:
                    wins_a += 1
                    if a_color == RED:
                        red_a += 1
                    else:
                        blue_a += 1
                game_logs.append({
                    "pair": p_idx,
                    "a_color": "RED" if a_color == RED else "BLUE",
                    "winner": "RED" if winner == RED else "BLUE",
                    "a_won": a_won,
                    "plies": len(moves_notation),
                    "forfeit": forfeit_reason,
                })
                if verbose:
                    gn = p_idx * 2 + swap + 1
                    print(f"  Game {gn:3d}/{pairs*2}: {name_a}({'R' if a_color==RED else 'B'}) "
                          f"{'WIN' if a_won else 'LOSS'} in {len(moves_notation)} plies"
                          + (f" [{forfeit_reason}]" if forfeit_reason else ""), flush=True)
    finally:
        eng_a.close()
        eng_b.close()

    n = pairs * 2
    wr = wins_a / max(1, n)
    summary = {
        "engine_a": name_a,
        "engine_b": name_b,
        "cmd_a": cmd_a,
        "cmd_b": cmd_b,
        "games": n,
        "wins_a": wins_a,
        "win_rate_a": round(wr * 100, 2),
        "elo_diff_a": _elo_diff(wr),
        "ci95": _wilson_ci(wins_a, n),
        "red_a": f"{red_a}/{pairs}",
        "blue_a": f"{blue_a}/{pairs}",
        "illegal_a": illegal_a,
        "illegal_b": illegal_b,
        "avg_moves": round(total_moves / max(1, n), 2),
        "avg_ms_a": round(sum(times_a) / max(1, len(times_a)), 1),
        "avg_ms_b": round(sum(times_b) / max(1, len(times_b)), 1),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "games_detail": game_logs,
    }
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Two-engine GTP/HTP Hex Arena Referee")
    parser.add_argument("--cmd-a", required=True, help="Command line for Engine A")
    parser.add_argument("--cmd-b", required=True, help="Command line for Engine B")
    parser.add_argument("--name-a", default="EngineA")
    parser.add_argument("--name-b", default="EngineB")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--out", default=str(WORKSPACE_ROOT / "evaluation" / "external_elo" / "gtp_match.json"))
    args = parser.parse_args(argv)

    summary = run_gtp_match(
        args.cmd_a, args.cmd_b,
        name_a=args.name_a, name_b=args.name_b,
        pairs=args.pairs, out_path=args.out,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "games_detail"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
