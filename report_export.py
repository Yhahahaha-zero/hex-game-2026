# -*- coding: utf-8 -*-
"""棋局报告、CSV 和界面截图导出。"""
import csv
from datetime import datetime
import json
from pathlib import Path

import pygame

from hex_board import COLOR_NAMES, cell_name
from hex_notation import export_game_txt
from game_records import save_match_record


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
REPORTS_DIR = WORKSPACE_ROOT / "artifacts" / "reports"


def capture_screen(screen, output_dir=None, name=None):
    """保存当前 pygame 逻辑画布。"""
    output_dir = Path(output_dir or (REPORTS_DIR / "screenshots"))
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = name or f"hex_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
    path = output_dir / filename
    pygame.image.save(screen, str(path))
    return path


def export_report_bundle(engine, mode, player_labels, timer=None, screen=None,
                         search_stats=None, output_dir=None, note=None,
                         game_timers=None, ai_metadata=None):
    """导出一次完整报告目录并返回所有产物路径。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = Path(output_dir or REPORTS_DIR)
    report_dir = root / f"report_{stamp}"
    report_dir.mkdir(parents=True, exist_ok=False)

    match_path = save_match_record(
        engine,
        mode,
        player_labels,
        timer,
        path=report_dir / "match.json",
        game_timers=game_timers,
        ai_metadata=ai_metadata,
    )
    labels = dict(player_labels or {})
    moves = []
    for item in engine.history:
        row = dict(item)
        row["side"] = labels.get(row.get("side"), row.get("side"))
        moves.append(row)
    moves_path = report_dir / "moves.csv"
    _write_csv(moves_path, moves, [
        "game", "no", "color", "side", "cell", "q", "r", "ms", "reason",
    ])

    search_rows = []
    for index, item in enumerate(search_stats or (), 1):
        move = item.get("move")
        cell = ""
        q = ""
        r = ""
        if move and len(move) == 2:
            q, r = move[0], move[1]
            cell = cell_name(q, r)
        val = item.get("value")
        if val is None:
            val = item.get("score", 0)
        search_rows.append({
            "rank": index,
            "cell": cell,
            "q": q,
            "r": r,
            "visits": item.get("visits", 0),
            "prior": item.get("prior", 0),
            "value": val if val is not None else 0,
        })
    stats_path = None
    if search_rows:
        stats_path = report_dir / "mcts_stats.csv"
        _write_csv(stats_path, search_rows, [
            "rank", "cell", "q", "r", "visits", "prior", "value",
        ])

    timer_values = timer.snapshot() if timer else {}
    raw_winner = engine.match_winner()
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": {"key": int(mode), "name": mode.label},
        "players": labels,
        "state": engine.state,
        "game_no": engine.game_no,
        "move_count": len(moves),
        "match_score": {
            labels.get(side, side): score
            for side, score in engine.match_score.items()
        },
        "match_winner": labels.get(raw_winner, raw_winner) if raw_winner else None,
        "timers_seconds": {
            COLOR_NAMES[key]: round(float(value), 2)
            for key, value in timer_values.items()
        },
        "note": note or "",
    }
    if game_timers:
        summary["game_timers_seconds"] = {
            str(g): {
                COLOR_NAMES.get(int(k), str(k)): round(float(v), 2)
                for k, v in snap.items()
            }
            for g, snap in sorted(game_timers.items())
        }
    if ai_metadata:
        summary["ai_metadata"] = dict(ai_metadata)
    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 为已完成对局附带正式 TXT 棋谱（编码或队名不兼容时跳过，不影响主报告导出）
    notation_paths = []
    for result in getattr(engine, "results", ()):
        game_no = result.get("game")
        try:
            sides = engine.sides_for_game(game_no)
            red_name = labels.get(sides[1], sides[1])
            blue_name = labels.get(sides[2], sides[2])
            if red_name == blue_name:
                red_name, blue_name = sides[1], sides[2]
            txt_path = export_game_txt(
                engine,
                time_location=datetime.now().strftime("%Y.%m.%d local"),
                event_name="Hex Match",
                game_no=game_no,
                path=report_dir / f"notation_game_{game_no}.txt",
                red_team=red_name,
                blue_team=blue_name,
            )
            notation_paths.append(txt_path)
        except Exception:
            continue

    screenshot_path = None
    if screen is not None:
        screenshot_path = capture_screen(screen, report_dir, "screenshot.png")

    return {
        "directory": report_dir,
        "match_json": match_path,
        "moves_csv": moves_path,
        "mcts_csv": stats_path,
        "summary_json": summary_path,
        "notation_files": tuple(notation_paths),
        "screenshot": screenshot_path,
    }


def _write_csv(path, rows, fieldnames):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
