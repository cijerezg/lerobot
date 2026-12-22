"""Deterministic counterfactual & goal-mismatch Lego root builder for FlowDPG Critic training.

Creates inspectable, zero-video-bloat (hardlinked) LeRobot dataset roots on disk so every counterfactual
subtask trajectory is 100% deterministic, verifiable, and auditable before critic training:

1. Coordinate-Swap Counterfactual Roots (`<root>-cf-coord1-v1`, `<root>-cf-coord2-v1`, ...):
   - Tracks live 16x8 green-board occupancy (`x in 0..15, y in 0..7`, including the glued yellow 2x2 L-corner
     at `(0,0),(1,0),(0,1)` and every previously placed brick in the recording episode).
   - For each placed brick sequence, generates `num_coord_swaps` (>= 2) distinct, physically unoccupied target
     coordinates matching the brick's exact footprint (`WxL` or `2x2 corner`), separated by >= 4.0 studs from
     the actual landed placement (and >= 3.5 studs from each other).
   - Preserves `approach -> grasp -> move <piece> to (x', y')` and **fails & terminates the task right at the
     end of `move`** (`outcome = "wrong_target"`, soft terminal value `v_wrong = -0.65`).

2. Piece-Swap Counterfactual Root (`<root>-cf-piece-v1`):
   - For each brick attempt in a recording episode, selects only from **distinct pieces picked in a LATER
     sub-episode of the same recording episode** (not picked from `"on the green board"`), guaranteeing that
     both bricks are physically visible on the table right now in the camera views.
   - Swaps `approach` and `grasp` to the distractor brick's exact `approach`/`grasp` strings and **fails &
     terminates the task right at the end of `grasp`** (`outcome = "wrong_piece"`, `v_wrong = -0.65`).

3. Original-Goal Rollout Root (`<rollout_actual_root>` -> `<rollout_goal_root>`):
   - Compares hindsight physical annotations (`actual` piece & landed `target_coords`) against the recorded
     inference console prompt (`meta/online_labels.parquet` `recorded_subtask`):
     * Right piece & right spot -> `outcome = "success"` (`0.00`).
     * Right piece & wrong spot -> rewrites `move` to the commanded coordinates and terminates in
       `outcome = "wrong_target"` (`v_wrong = -0.65`) at the end of `move`.
     * Wrong piece picked -> rewrites `approach`/`grasp` to the commanded piece and terminates in
       `outcome = "wrong_piece"` (`v_wrong = -0.65`) at the end of `grasp`.
     * Physical miss/drop/stall -> rewrites subtasks to the commanded piece/goal and keeps `outcome = "mistake"`
       (`v_fail = -1.00`).

Usage:
    uv run python -m lerobot.annotation.rebot.build_counterfactual_roots \\
        --roots outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v2 \\
                outputs/data/rebot_teleop_2026-12-13-lego2-cut-v1-annotated-v2 \\
                outputs/data/rebot_teleop_2026-12-19-lego3-cut-v1-annotated-v1 \\
                outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v1 \\
        --num-coord-swaps 2 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lerobot.annotation.rebot.validate_window_labels import DIM_RE, MOVE_RE
from lerobot.rl.flowdpg.episodes import (
    _normalize_piece_name,
    build_chained_episodes,
    subtask_verb,
)

COORD_PAIR_RE = re.compile(r"\((-?\d+),\s*(-?\d+)\)-\((-?\d+),\s*(-?\d+)\)")


def _unlink_for_rewrite(path: Path) -> Path:
    if path.exists() or path.is_symlink():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _hardlink_tree(src_root: Path, dst_root: Path, *, overwrite: bool = False) -> None:
    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"Destination {dst_root} already exists (pass --overwrite to rebuild)")
        shutil.rmtree(dst_root)
    for dirpath, _, files in os.walk(src_root):
        rel = Path(dirpath).relative_to(src_root)
        target_dir = dst_root / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            s = Path(dirpath) / fname
            d = target_dir / fname
            if s.is_symlink():
                os.symlink(os.path.realpath(s), d)
            else:
                os.link(s, d)


def _deterministic_rng(seed: int, *parts: Any) -> np.random.Generator:
    key = ":".join([str(seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(digest)


def _parse_box(coords_str: str) -> tuple[int, int, int, int] | None:
    m = COORD_PAIR_RE.search(coords_str.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


def _box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def _center_dist(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay = _box_center(a)
    bx, by = _box_center(b)
    return math.hypot(ax - bx, ay - by)


class BoardOccupancy:
    """Tracks live 16x8 green-board stud heights and top-most brick ownership per recording episode."""

    def __init__(self) -> None:
        self.height = np.zeros((16, 8), dtype=np.int32)
        self.top_uid = np.full((16, 8), -999, dtype=np.int32)
        self.top_piece: list[list[str]] = [["" for _ in range(8)] for _ in range(16)]
        # Glued yellow 2x2 L-corner at (0, 0), (1, 0), (0, 1)
        for gx, gy in ((0, 0), (1, 0), (0, 1)):
            self.height[gx, gy] = 1
            self.top_uid[gx, gy] = -1
            self.top_piece[gx][gy] = "yellow 2x2 corner"

    def mark_placed(self, uid: int, piece: str, box: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = box
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(15, x2), min(7, y2)
        if cx1 > cx2 or cy1 > cy2:
            return
        base_h = int(self.height[cx1 : cx2 + 1, cy1 : cy2 + 1].max())
        new_h = base_h + 1
        norm_p = _normalize_piece_name(piece)
        for x in range(cx1, cx2 + 1):
            for y in range(cy1, cy2 + 1):
                self.height[x, y] = new_h
                self.top_uid[x, y] = uid
                self.top_piece[x][y] = norm_p

    def enumerate_valid_swaps(
        self,
        piece: str,
        actual_box: tuple[int, int, int, int],
        *,
        min_dist_from_actual: float = 4.0,
    ) -> list[tuple[int, tuple[int, int, int, int], str, str]]:
        """Return ``[(tier, box, move_subtask_str, coords_str), ...]`` sorted by tier (0=open L1 same-orient,
        1=open L1 rot-orient, 2=clean on-top L2+ same-orient, 3=clean on-top L2+ rot-orient)."""
        ax1, ay1, ax2, ay2 = actual_box
        dx, dy = ax2 - ax1 + 1, ay2 - ay1 + 1
        norm_p = _normalize_piece_name(piece)
        is_corner = "corner" in norm_p

        orientations = [(0, dx, dy)]
        if dx != dy:
            orientations.append((1, dy, dx))

        candidates: list[tuple[int, tuple[int, int, int, int], str, str]] = []
        for rot_flag, span_x, span_y in orientations:
            if span_x > 16 or span_y > 8:
                continue
            for bx1 in range(0, 16 - span_x + 1):
                bx2 = bx1 + span_x - 1
                for by1 in range(0, 8 - span_y + 1):
                    by2 = by1 + span_y - 1
                    box = (bx1, by1, bx2, by2)
                    if _center_dist(box, actual_box) < min_dist_from_actual:
                        continue
                    h_patch = self.height[bx1 : bx2 + 1, by1 : by2 + 1]
                    coords_str = f"({bx1}, {by1})-({bx2}, {by2})"
                    open_clause = f" open ({bx1}, {by1})" if is_corner else ""
                    if int(h_patch.max()) == 0:
                        move_txt = f"move {norm_p} to {coords_str}{open_clause}"
                        if MOVE_RE.match(move_txt):
                            candidates.append((rot_flag, box, move_txt, coords_str))
                    elif int(h_patch.min()) == int(h_patch.max()) and int(h_patch.min()) >= 1:
                        u_patch = self.top_uid[bx1 : bx2 + 1, by1 : by2 + 1]
                        if int(u_patch.min()) == int(u_patch.max()) and int(u_patch.min()) >= 0:
                            under_p = self.top_piece[bx1][by1]
                            if under_p and "corner" not in under_p:
                                move_txt = f"move {norm_p} to {coords_str}{open_clause} on top of {under_p}"
                                if MOVE_RE.match(move_txt):
                                    candidates.append((2 + rot_flag, box, move_txt, coords_str))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates


def _pick_k_coord_swaps(
    board: BoardOccupancy,
    piece: str,
    actual_box: tuple[int, int, int, int],
    k: int,
    rng: np.random.Generator,
) -> list[tuple[tuple[int, int, int, int], str, str]]:
    """Deterministically pick ``k`` well-separated, physically unoccupied coordinate swaps."""
    cands = board.enumerate_valid_swaps(piece, actual_box, min_dist_from_actual=4.0)
    if len(cands) < k:
        cands = board.enumerate_valid_swaps(piece, actual_box, min_dist_from_actual=3.0)
    if not cands:
        return []

    # Group by tier preference (prefer Tier 0/1 open baseplate before Tier 2/3 stacked)
    open_l1 = [c for c in cands if c[0] in (0, 1)]
    pool = open_l1 if len(open_l1) >= k else cands

    # Shuffle deterministically within each tier so picks cover diverse board regions while prioritizing Tier 0
    by_tier: dict[int, list[tuple[int, tuple[int, int, int, int], str, str]]] = {}
    for c in pool:
        by_tier.setdefault(c[0], []).append(c)
    ordered_pool: list[tuple[int, tuple[int, int, int, int], str, str]] = []
    for tier_id in sorted(by_tier):
        tier_list = list(by_tier[tier_id])
        perm = rng.permutation(len(tier_list)).tolist()
        ordered_pool.extend(tier_list[i] for i in perm)

    chosen: list[tuple[tuple[int, int, int, int], str, str]] = []
    for min_sep in (3.5, 2.5, 1.5, 0.0):
        for _, box, move_txt, coords_str in ordered_pool:
            if len(chosen) >= k:
                break
            if any(b == box for (b, _, _) in chosen):
                continue
            if all(_center_dist(box, prev_b) >= min_sep for (prev_b, _, _) in chosen):
                chosen.append((box, move_txt, coords_str))
        if len(chosen) >= k:
            break
    return chosen


def _write_modified_root(
    src_root: Path,
    dst_root: Path,
    new_ep_meta: pd.DataFrame,
    new_sub_episodes: pd.DataFrame,
    manifest: dict[str, Any],
    readme_text: str,
    *,
    overwrite: bool = False,
) -> None:
    """Create ``dst_root`` via hardlinks and rewrite subtask tables + data subtask_index cleanly."""
    _hardlink_tree(src_root, dst_root, overwrite=overwrite)

    # Rebuild subtasks.parquet & frame-level subtask_index mapping
    ordered_subtasks = sorted({str(s) for s in new_ep_meta["subtask"].tolist() if str(s)})
    sub_to_idx = {s: i for i, s in enumerate(ordered_subtasks)}
    subtasks_df = pd.DataFrame(
        {"subtask_index": list(range(len(ordered_subtasks)))},
        index=pd.Index(ordered_subtasks, name="subtask"),
    )
    subtasks_df.to_parquet(_unlink_for_rewrite(dst_root / "meta" / "subtasks.parquet"))

    new_ep_meta = new_ep_meta.sort_values(["episode_index", "from_index"]).reset_index(drop=True)
    # Re-number segment_index per episode_index
    seg_indices = []
    for _, grp in new_ep_meta.groupby("episode_index", sort=False):
        seg_indices.extend(range(len(grp)))
    new_ep_meta["segment_index"] = np.asarray(seg_indices, dtype=np.int64)
    new_ep_meta.to_parquet(_unlink_for_rewrite(dst_root / "meta" / "episode_metadata.parquet"), index=False)

    # Update subtask_windows.json
    windows_json: dict[str, list[dict[str, Any]]] = {}
    for _, r in new_ep_meta.iterrows():
        ep_key = str(int(r["episode_index"]))
        windows_json.setdefault(ep_key, []).append(
            {"from_index": int(r["from_index"]), "to_index": int(r["to_index"]), "subtask": str(r["subtask"])}
        )
    _unlink_for_rewrite(dst_root / "meta" / "subtask_windows.json").write_text(json.dumps(windows_json, indent=2))

    # Write sub_episodes.parquet
    new_sub_episodes = new_sub_episodes.sort_values(["episode_index", "from_index"]).reset_index(drop=True)
    u_indices = []
    for _, grp in new_sub_episodes.groupby("episode_index", sort=False):
        u_indices.extend(range(len(grp)))
    new_sub_episodes["unit_index"] = np.asarray(u_indices, dtype=np.int64)
    new_sub_episodes.to_parquet(_unlink_for_rewrite(dst_root / "meta" / "sub_episodes.parquet"), index=False)

    # Update data/*/*.parquet if subtask_index column is present
    total_frames = int(new_ep_meta["to_index"].max())
    frame_sub_idx = np.full(total_frames, -1, dtype=np.int64)
    for _, r in new_ep_meta.iterrows():
        frame_sub_idx[int(r["from_index"]) : int(r["to_index"])] = sub_to_idx[str(r["subtask"])]
    assert (frame_sub_idx >= 0).all(), f"{dst_root}: frames missing subtask assignment"

    for pq_file in sorted(dst_root.glob("data/*/*.parquet")):
        df_d = pd.read_parquet(pq_file)
        if "subtask_index" in df_d.columns:
            idx_vals = df_d["index"].to_numpy(dtype=np.int64)
            df_d["subtask_index"] = frame_sub_idx[idx_vals]
            df_d.to_parquet(_unlink_for_rewrite(pq_file), index=False)

    _unlink_for_rewrite(dst_root / "meta" / "counterfactual_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    _unlink_for_rewrite(dst_root / "README.md").write_text(readme_text)


def build_coord_and_piece_roots_for_source(
    src_root: Path,
    *,
    num_coord_swaps: int = 2,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build ``<src_root>-cf-coord{1..K}-v1`` and ``<src_root>-cf-piece-v1`` deterministically."""
    src_root = src_root.resolve()
    ep_meta_orig = pd.read_parquet(src_root / "meta" / "episode_metadata.parquet").sort_values(
        ["episode_index", "from_index"]
    ).reset_index(drop=True)
    chained_eps = build_chained_episodes(src_root)

    # Prepare per-slot segment rewrites & counterfactual sub_episode rows
    coord_rewrites: list[dict[int, str]] = [{} for _ in range(num_coord_swaps)]
    coord_sub_rows: list[list[dict[str, Any]]] = [[] for _ in range(num_coord_swaps)]
    coord_records: list[list[dict[str, Any]]] = [[] for _ in range(num_coord_swaps)]

    piece_rewrites: dict[int, str] = {}
    piece_sub_rows: list[dict[str, Any]] = []
    piece_records: list[dict[str, Any]] = []

    by_rec_ep: dict[int, list[Any]] = {}
    for cep in chained_eps:
        by_rec_ep.setdefault(cep.recording_episode_index, []).append(cep)

    # Check episode video provenance so split episodes from the same continuous recording carry board state
    ep_table_files = sorted((src_root / "meta" / "episodes").rglob("*.parquet"))
    ep_vid_info: dict[int, tuple[int, float]] = {}
    if ep_table_files:
        ep_tbl = pd.concat([pd.read_parquet(p) for p in ep_table_files], ignore_index=True)
        vcol_f = "videos/observation.images.top/file_index"
        vcol_t = "videos/observation.images.top/from_timestamp"
        if vcol_f in ep_tbl.columns and vcol_t in ep_tbl.columns:
            for _, er in ep_tbl.iterrows():
                ep_vid_info[int(er["episode_index"])] = (int(er[vcol_f]), float(er[vcol_t]))

    prev_vid_file: int | None = None
    prev_vid_ts: float = -1.0
    carried_board: BoardOccupancy | None = None

    for rec_ep, ceps in sorted(by_rec_ep.items()):
        ep_segs = ep_meta_orig[ep_meta_orig["episode_index"] == rec_ep]
        cur_vid = ep_vid_info.get(rec_ep)
        # Inherit board state if this episode is a later slice of the exact same recording video file
        # AND none of this episode's explicit Layer-1 placements collide with the carried board (which would mean a board reset).
        inherit = False
        if carried_board is not None and cur_vid is not None and prev_vid_file == cur_vid[0] and cur_vid[1] > prev_vid_ts:
            l1_conflict = False
            for cep_chk in ceps:
                if not cep_chk.placed:
                    continue
                ov_chk = ep_segs[(ep_segs["to_index"] > cep_chk.from_index) & (ep_segs["from_index"] < cep_chk.to_index)]
                m_txts = [str(r["subtask"]).strip() for _, r in ov_chk.iterrows() if subtask_verb(str(r["subtask"])) == "move"]
                if m_txts:
                    mm = MOVE_RE.match(m_txts[-1])
                    bx = _parse_box(m_txts[-1])
                    if mm and not mm.group("layer") and bx is not None:
                        patch = carried_board.height[max(0, bx[0]) : min(15, bx[2]) + 1, max(0, bx[1]) : min(7, bx[3]) + 1]
                        if patch.size > 0 and int(patch.max()) > 0:
                            l1_conflict = True
                            break
            inherit = not l1_conflict

        board = carried_board if inherit and carried_board is not None else BoardOccupancy()
        if cur_vid is not None:
            prev_vid_file, prev_vid_ts = cur_vid

        # Pre-seed pre-existing base bricks when an episode starts mid-build:
        # 1) Any "on top of <piece>" or "second..sixth layer" move whose footprint wasn't placed earlier in this episode
        placed_so_far: set[tuple[int, int]] = set()
        for cep_pre in ceps:
            ov_pre = ep_segs[(ep_segs["to_index"] > cep_pre.from_index) & (ep_segs["from_index"] < cep_pre.to_index)]
            for _, r_pre in ov_pre.iterrows():
                s_pre = str(r_pre["subtask"]).strip()
                mm = MOVE_RE.match(s_pre)
                if mm and mm.group("layer"):
                    bx = _parse_box(s_pre)
                    if bx is not None:
                        cells = {(x, y) for x in range(max(0, bx[0]), min(15, bx[2]) + 1) for y in range(max(0, bx[1]), min(7, bx[3]) + 1)}
                        if not (cells & placed_so_far):
                            under = mm.group("layer")
                            under_p = under[len("on top of ") :].strip() if under.startswith("on top of ") else "preexisting brick"
                            if int(board.height[max(0, bx[0]) : min(15, bx[2]) + 1, max(0, bx[1]) : min(7, bx[3]) + 1].max()) == 0:
                                board.mark_placed(-2, under_p, bx)
            if cep_pre.placed:
                bx_p = _parse_box(cep_pre.target_coords)
                if bx_p is not None:
                    for x in range(max(0, bx_p[0]), min(15, bx_p[2]) + 1):
                        for y in range(max(0, bx_p[1]), min(7, bx_p[3]) + 1):
                            placed_so_far.add((x, y))

        # 2) Known pre-built initial board fixtures in rollout sessions started mid-build
        if "rollouts_2026-12-21b" in src_root.name:
            # Leftover white 2x6 at west edge from roll21 ep7
            if int(board.height[14:16, 0:7].max()) == 0:
                board.mark_placed(-3, "white 2x6", (14, 0, 15, 6))
        elif "rollouts_2026-12-21-lego" in src_root.name and rec_ep <= 4:
            for pre_p, pre_bx in (("grey 2x4", (0, 4, 3, 5)), ("tan 2x4", (6, 4, 7, 7)), ("white 2x6", (8, 1, 9, 6))):
                if int(board.height[pre_bx[0] : pre_bx[2] + 1, pre_bx[1] : pre_bx[3] + 1].max()) == 0:
                    board.mark_placed(-3, pre_p, pre_bx)

        # Pre-extract each chained episode's segments and table-pickup approach/grasp signature for piece swaps
        cep_infos: list[dict[str, Any]] = []
        for cep in ceps:
            ov = ep_segs[(ep_segs["to_index"] > cep.from_index) & (ep_segs["from_index"] < cep.to_index)]
            app_txts = [str(r["subtask"]) for _, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "approach"]
            grp_txts = [str(r["subtask"]) for _, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "grasp"]
            on_board = any("on the green board" in s for s in (app_txts + grp_txts))
            cep_infos.append(
                {
                    "cep": cep,
                    "segs": ov,
                    "last_approach": app_txts[-1] if app_txts else None,
                    "last_grasp": grp_txts[-1] if grp_txts else None,
                    "from_table": (not on_board) and bool(app_txts or grp_txts),
                }
            )

        for idx_c, info in enumerate(cep_infos):
            cep = info["cep"]
            ov: pd.DataFrame = info["segs"]

            # --- 1. Coordinate Swaps (K >= 2 distinct unoccupied board spots per placed brick) ---
            move_rows = [
                (seg_df_idx, r)
                for seg_df_idx, r in ov.iterrows()
                if subtask_verb(str(r["subtask"])) == "move" and MOVE_RE.match(str(r["subtask"]).strip())
            ]
            actual_box = _parse_box(cep.target_coords) or (
                _parse_box(str(move_rows[-1][1]["subtask"])) if move_rows else None
            )

            if cep.placed and move_rows and actual_box is not None:
                last_move_df_idx, last_move_row = move_rows[-1]
                # Find the consecutive move (+ optional pre-release adjust) block of the final successful placement:
                # Fail right at the end of `move` (when the robot arrives at the wrong target coordinates).
                move_start = int(last_move_row["from_index"])
                move_end = int(last_move_row["to_index"])
                rng_c = _deterministic_rng(seed, "coord", src_root.name, rec_ep, cep.chained_index)
                picked_swaps = _pick_k_coord_swaps(board, cep.piece, actual_box, num_coord_swaps, rng_c)

                for slot_k, (sw_box, sw_move_txt, sw_coords_str) in enumerate(picked_swaps):
                    coord_rewrites[slot_k][int(last_move_df_idx)] = sw_move_txt
                    coord_sub_rows[slot_k].append(
                        {
                            "episode_index": int(rec_ep),
                            "unit_index": 0,
                            "from_index": int(cep.from_index),
                            "to_index": int(move_end),
                            "first_swapped_index": int(move_start),
                            "piece": str(cep.piece),
                            "target_coords": sw_coords_str,
                            "outcome": "wrong_target",
                            "placed": False,
                            "had_mistake": True,
                            "mistake_types": "wrong_target",
                            "note": (
                                f"Counterfactual coord_swap #{slot_k + 1}: requested {sw_move_txt!r}, "
                                f"actual trajectory moved to {cep.target_coords} ({_center_dist(sw_box, actual_box):.1f} studs away); "
                                f"task fails at end of move ({move_end})."
                            ),
                        }
                    )
                    coord_records[slot_k].append(
                        {
                            "recording_episode": int(rec_ep),
                            "source_chained_index": int(cep.chained_index),
                            "from_index": int(cep.from_index),
                            "first_swapped_index": int(move_start),
                            "to_index": int(move_end),
                            "piece": str(cep.piece),
                            "actual_move": str(last_move_row["subtask"]),
                            "swapped_move": sw_move_txt,
                            "actual_coords": str(cep.target_coords),
                            "swapped_coords": sw_coords_str,
                            "center_distance_studs": round(_center_dist(sw_box, actual_box), 2),
                        }
                    )

            # --- 2. Piece Swap (distinct piece picked from the table in a LATER unit of the same episode) ---
            # Locate the first approach+grasp attempt in `ov` that actually grasps (followed by move/release or placed).
            has_transport = any(subtask_verb(str(r["subtask"])) in ("move", "release") for _, r in ov.iterrows())
            grasp_rows = [(seg_df_idx, r) for seg_df_idx, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "grasp"]
            if has_transport and grasp_rows:
                # Use the final successful grasp of `ov` (and its immediately preceding approach if present)
                g_df_idx, g_row = grasp_rows[-1]
                g_start, g_end = int(g_row["from_index"]), int(g_row["to_index"])
                preceding_apps = [
                    (seg_df_idx, r)
                    for seg_df_idx, r in ov.iterrows()
                    if int(r["to_index"]) == g_start and subtask_verb(str(r["subtask"])) == "approach"
                ]
                p_from = int(preceding_apps[-1][1]["from_index"]) if preceding_apps else g_start

                later_distractors = [
                    later
                    for later in cep_infos[idx_c + 1 :]
                    if later["from_table"]
                    and _normalize_piece_name(later["cep"].piece) != _normalize_piece_name(cep.piece)
                    and later["last_grasp"] is not None
                ]
                # Deduplicate by normalized distractor piece + grasp text
                seen_d: set[str] = set()
                unique_distractors = []
                for d in later_distractors:
                    key_d = str(d["last_grasp"])
                    if key_d not in seen_d:
                        seen_d.add(key_d)
                        unique_distractors.append(d)

                if unique_distractors:
                    rng_p = _deterministic_rng(seed, "piece", src_root.name, rec_ep, cep.chained_index)
                    picked_d = unique_distractors[int(rng_p.integers(0, len(unique_distractors)))]
                    d_grasp = str(picked_d["last_grasp"])
                    d_app = (
                        str(picked_d["last_approach"])
                        if picked_d["last_approach"] is not None
                        else "approach " + d_grasp[len("grasp ") :]
                    )
                    if preceding_apps:
                        piece_rewrites[int(preceding_apps[-1][0])] = d_app
                    piece_rewrites[int(g_df_idx)] = d_grasp
                    d_piece = _normalize_piece_name(picked_d["cep"].piece)
                    piece_sub_rows.append(
                        {
                            "episode_index": int(rec_ep),
                            "unit_index": 0,
                            "from_index": int(p_from),
                            "to_index": int(g_end),
                            "first_swapped_index": int(p_from),
                            "piece": d_piece,
                            "target_coords": "",
                            "outcome": "wrong_piece",
                            "placed": False,
                            "had_mistake": True,
                            "mistake_types": "wrong_piece",
                            "note": (
                                f"Counterfactual piece_swap: requested {d_grasp!r} (present on table, picked later in "
                                f"unit {picked_d['cep'].chained_index}), actual trajectory approached & grasped "
                                f"{cep.piece!r}; task fails at end of grasp ({g_end})."
                            ),
                        }
                    )
                    piece_records.append(
                        {
                            "recording_episode": int(rec_ep),
                            "source_chained_index": int(cep.chained_index),
                            "distractor_source_chained_index": int(picked_d["cep"].chained_index),
                            "from_index": int(p_from),
                            "to_index": int(g_end),
                            "actual_piece": str(cep.piece),
                            "swapped_piece": d_piece,
                            "swapped_approach": d_app,
                            "swapped_grasp": d_grasp,
                        }
                    )

            # Advance live board state with actual physical placement
            if cep.placed and actual_box is not None:
                board.mark_placed(cep.chained_index, cep.piece, actual_box)
        carried_board = board

    summary_out: dict[str, Any] = {"source_root": str(src_root), "coord_roots": [], "piece_root": None}

    # Materialize <src_root>-cf-coord{1..K}-v1
    for slot_k in range(num_coord_swaps):
        if not coord_sub_rows[slot_k]:
            continue
        dst_c = src_root.parent / f"{src_root.name}-cf-coord{slot_k + 1}-v1"
        em_c = ep_meta_orig.copy()
        for df_i, new_txt in coord_rewrites[slot_k].items():
            em_c.loc[df_i, "subtask"] = new_txt
        sub_df_c = pd.DataFrame(coord_sub_rows[slot_k])
        manifest_c = {
            "kind": "coord_swap",
            "slot": slot_k + 1,
            "seed": seed,
            "parent_root": str(src_root.relative_to(Path.cwd()) if src_root.is_relative_to(Path.cwd()) else src_root),
            "num_swapped_episodes": len(coord_records[slot_k]),
            "records": coord_records[slot_k],
        }
        readme_c = (
            f"# {dst_c.name}\n\nDeterministic Coordinate-Swap Counterfactual Root (slot #{slot_k + 1}) derived from "
            f"`{src_root.name}` (`seed={seed}`).\n"
            f"- Videos & depth PNGs are hardlinked; shares `VideoVAE` & wrist-depth caches with `{src_root.name}`.\n"
            f"- {len(coord_records[slot_k])} placed brick sequences rewritten to unoccupied 16x8 board coordinates "
            f"(>= 4 studs from actual placement) and terminated in `wrong_target` soft failure at the end of `move`.\n"
        )
        _write_modified_root(src_root, dst_c, em_c, sub_df_c, manifest_c, readme_c, overwrite=overwrite)
        summary_out["coord_roots"].append({"root": str(dst_c), "episodes": len(coord_records[slot_k])})

    # Materialize <src_root>-cf-piece-v1
    if piece_sub_rows:
        dst_p = src_root.parent / f"{src_root.name}-cf-piece-v1"
        em_p = ep_meta_orig.copy()
        for df_i, new_txt in piece_rewrites.items():
            em_p.loc[df_i, "subtask"] = new_txt
        sub_df_p = pd.DataFrame(piece_sub_rows)
        manifest_p = {
            "kind": "piece_swap",
            "seed": seed,
            "parent_root": str(src_root.relative_to(Path.cwd()) if src_root.is_relative_to(Path.cwd()) else src_root),
            "num_swapped_episodes": len(piece_records),
            "records": piece_records,
        }
        readme_p = (
            f"# {dst_p.name}\n\nDeterministic Piece-Swap Counterfactual Root derived from `{src_root.name}` (`seed={seed}`).\n"
            f"- Videos & depth PNGs are hardlinked; shares `VideoVAE` & wrist-depth caches with `{src_root.name}`.\n"
            f"- {len(piece_records)} brick attempts rewritten to a distinct distractor brick confirmed sitting on the table "
            f"(picked later in the same recording episode) and terminated in `wrong_piece` soft failure at the end of `grasp`.\n"
        )
        _write_modified_root(src_root, dst_p, em_p, sub_df_p, manifest_p, readme_p, overwrite=overwrite)
        summary_out["piece_root"] = {"root": str(dst_p), "episodes": len(piece_records)}

    return summary_out


def build_goal_rollout_root(
    actual_root: Path,
    *,
    raw_root_with_online_labels: Path | None = None,
    dst_root: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build the original-commanded-goal root (`-goal-v1`) from hindsight `-actual-v1` + `online_labels.parquet`."""
    actual_root = actual_root.resolve()
    ol_root = (raw_root_with_online_labels or actual_root).resolve()
    ol_path = ol_root / "meta" / "online_labels.parquet"
    if not ol_path.is_file():
        raise FileNotFoundError(f"Missing online_labels.parquet at {ol_path}")

    if dst_root is None:
        if "-actual-" in actual_root.name:
            dst_name = actual_root.name.replace("-actual-", "-goal-")
        else:
            dst_name = f"{actual_root.name}-goal-v1"
        dst_root = actual_root.parent / dst_name
    dst_root = dst_root.resolve()

    ol_df = pd.read_parquet(ol_path).sort_values("index").reset_index(drop=True)
    ep_meta = pd.read_parquet(actual_root / "meta" / "episode_metadata.parquet").sort_values(
        ["episode_index", "from_index"]
    ).reset_index(drop=True)
    sub_ep = pd.read_parquet(actual_root / "meta" / "sub_episodes.parquet").sort_values(
        ["episode_index", "from_index"]
    ).reset_index(drop=True)

    # Known eval script mapping (fallback when operator stayed on `approach`/`grasp` without advancing `n` to `move`)
    known_goal_moves_by_piece: dict[str, str] = {}
    for s_txt in ol_df["recorded_subtask"].unique():
        s_str = str(s_txt).strip()
        m = MOVE_RE.match(s_str)
        if m:
            known_goal_moves_by_piece[_normalize_piece_name(m.group("piece"))] = s_str

    em_goal = ep_meta.copy()
    goal_sub_rows: list[dict[str, Any]] = []
    goal_records: list[dict[str, Any]] = []

    for _, u in sub_ep.iterrows():
        rec_ep = int(u["episode_index"])
        u_lo, u_hi = int(u["from_index"]), int(u["to_index"])
        u_placed = bool(u["placed"])
        actual_piece = _normalize_piece_name(str(u["piece"]))
        actual_coords = str(u["target_coords"]).strip()

        ol_span = ol_df.iloc[u_lo:u_hi]
        rec_subs = [str(s).strip() for s in ol_span["recorded_subtask"].tolist() if str(s).strip()]
        non_home_subs = [s for s in rec_subs if not s.startswith("return home")]
        probe_subs = non_home_subs or rec_subs

        # Determine dominant commanded piece & commanded move/approach/grasp during this unit
        cmd_moves = [s for s in probe_subs if s.startswith("move ") and MOVE_RE.match(s)]
        cmd_apps = [s for s in probe_subs if s.startswith("approach ")]
        cmd_grps = [s for s in probe_subs if s.startswith("grasp ")]

        if cmd_moves:
            cmd_move_str = pd.Series(cmd_moves).mode().iloc[0]
            cmd_piece = _normalize_piece_name(MOVE_RE.match(cmd_move_str).group("piece"))  # type: ignore[union-attr]
        elif cmd_grps or cmd_apps:
            ref_ag = pd.Series(cmd_grps or cmd_apps).mode().iloc[0]
            _, rest = ref_ag.split(" ", 1)
            cmd_piece = _normalize_piece_name(rest)
            cmd_move_str = known_goal_moves_by_piece.get(cmd_piece, "")
        else:
            cmd_piece = actual_piece
            cmd_move_str = ""

        cmd_coords_box = _parse_box(cmd_move_str) if cmd_move_str else None
        actual_coords_box = _parse_box(actual_coords) if actual_coords else None

        ov = em_goal[(em_goal["episode_index"] == rec_ep) & (em_goal["to_index"] > u_lo) & (em_goal["from_index"] < u_hi)]
        move_segs = [(idx_s, r) for idx_s, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "move"]
        grasp_segs = [(idx_s, r) for idx_s, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "grasp"]

        same_piece = (cmd_piece == actual_piece) or (not cmd_piece)
        same_coords = (
            cmd_coords_box is None
            or (actual_coords_box is not None and actual_coords_box == cmd_coords_box)
        )

        if not same_piece and grasp_segs:
            # Picked/attempted a different piece than commanded -> fail at end of grasp with wrong_piece
            g_idx, g_row = grasp_segs[-1]
            g_end = int(g_row["to_index"])
            cmd_app_str = pd.Series(cmd_apps).mode().iloc[0] if cmd_apps else f"approach {cmd_piece}"
            cmd_grp_str = pd.Series(cmd_grps).mode().iloc[0] if cmd_grps else f"grasp {cmd_piece}"
            for idx_s, r in ov.iterrows():
                if int(r["to_index"]) <= g_end:
                    vb = subtask_verb(str(r["subtask"]))
                    if vb == "approach":
                        em_goal.loc[idx_s, "subtask"] = cmd_app_str
                    elif vb == "grasp":
                        em_goal.loc[idx_s, "subtask"] = cmd_grp_str
            goal_sub_rows.append(
                {
                    "episode_index": rec_ep,
                    "unit_index": 0,
                    "from_index": u_lo,
                    "to_index": g_end,
                    "first_swapped_index": u_lo,
                    "piece": cmd_piece,
                    "target_coords": f"({cmd_coords_box[0]}, {cmd_coords_box[1]})-({cmd_coords_box[2]}, {cmd_coords_box[3]})"
                    if cmd_coords_box
                    else "",
                    "outcome": "wrong_piece",
                    "placed": False,
                    "had_mistake": True,
                    "mistake_types": "wrong_piece",
                    "note": f"Commanded {cmd_piece!r}, policy acted on {actual_piece!r}; fails at grasp ({g_end}).",
                }
            )
            goal_records.append(
                {"episode": rec_ep, "frames": [u_lo, g_end], "status": "wrong_piece", "cmd_piece": cmd_piece, "actual_piece": actual_piece}
            )
        elif u_placed and same_piece and not same_coords and move_segs and cmd_move_str:
            # Placed right piece on WRONG spot -> rewrite move to commanded move & fail right at end of move!
            last_m_idx, last_m_row = move_segs[-1]
            m_start, m_end = int(last_m_row["from_index"]), int(last_m_row["to_index"])
            for idx_s, _ in move_segs:
                em_goal.loc[idx_s, "subtask"] = cmd_move_str
            cmd_c_str = f"({cmd_coords_box[0]}, {cmd_coords_box[1]})-({cmd_coords_box[2]}, {cmd_coords_box[3]})"  # type: ignore[index]
            goal_sub_rows.append(
                {
                    "episode_index": rec_ep,
                    "unit_index": 0,
                    "from_index": u_lo,
                    "to_index": m_end,
                    "first_swapped_index": m_start,
                    "piece": cmd_piece,
                    "target_coords": cmd_c_str,
                    "outcome": "wrong_target",
                    "placed": False,
                    "had_mistake": True,
                    "mistake_types": "wrong_target",
                    "note": (
                        f"Commanded {cmd_move_str!r}, policy moved & placed at {actual_coords}; "
                        f"task fails at end of move ({m_end})."
                    ),
                }
            )
            goal_records.append(
                {
                    "episode": rec_ep,
                    "frames": [u_lo, m_end],
                    "status": "wrong_target",
                    "cmd_move": cmd_move_str,
                    "actual_coords": actual_coords,
                }
            )
        else:
            # Either succeeded on the exact commanded goal, OR physically failed (missed grasp / dropped / stalled).
            if not u_placed and cmd_move_str and move_segs:
                for idx_s, _ in move_segs:
                    em_goal.loc[idx_s, "subtask"] = cmd_move_str
            row_dict = u.to_dict()
            row_dict["first_swapped_index"] = -1
            goal_sub_rows.append(row_dict)
            goal_records.append(
                {
                    "episode": rec_ep,
                    "frames": [u_lo, u_hi],
                    "status": "matched_success" if u_placed else "physical_failure",
                    "piece": actual_piece,
                    "coords": actual_coords,
                }
            )

    manifest_g = {
        "kind": "rollout_commanded_goal",
        "parent_root": str(actual_root.relative_to(Path.cwd()) if actual_root.is_relative_to(Path.cwd()) else actual_root),
        "online_labels_source": str(ol_path.relative_to(Path.cwd()) if ol_path.is_relative_to(Path.cwd()) else ol_path),
        "num_units": len(goal_records),
        "counts": pd.Series([r["status"] for r in goal_records]).value_counts().to_dict() if goal_records else {},
        "records": goal_records,
    }
    readme_g = (
        f"# {dst_root.name}\n\nCommanded-Goal Inference Rollout Root derived from `{actual_root.name}` + `online_labels.parquet`.\n"
        f"- Counts: `{manifest_g['counts']}`.\n"
        f"- Wrong-spot placements terminate in `wrong_target` (`v_wrong`) at the end of `move`; wrong-piece grasps terminate "
        f"in `wrong_piece` (`v_wrong`) at the end of `grasp`; physical misses/drops keep `mistake` (`v_fail`).\n"
    )
    _write_modified_root(
        actual_root,
        dst_root,
        em_goal,
        pd.DataFrame(goal_sub_rows),
        manifest_g,
        readme_g,
        overwrite=overwrite,
    )
    return {"goal_root": str(dst_root), "counts": manifest_g["counts"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build deterministic counterfactual & goal-mismatch Lego roots.")
    ap.add_argument("--roots", nargs="*", type=Path, default=[], help="Annotated Lego roots to expand with coord & piece swaps.")
    ap.add_argument("--num-coord-swaps", type=int, default=2, help="Number of distinct coordinate-swap roots per source (>= 2).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--goal-from-actual", type=Path, default=None, help="Build commanded-goal rollout root from hindsight-annotated rollout root.")
    ap.add_argument("--raw-rollout-root", type=Path, default=None, help="Raw rollout root carrying meta/online_labels.parquet.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    results = []
    for r in args.roots:
        res = build_coord_and_piece_roots_for_source(
            r,
            num_coord_swaps=args.num_coord_swaps,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        results.append(res)
        print(json.dumps(res, indent=2))

    if args.goal_from_actual is not None:
        gres = build_goal_rollout_root(
            args.goal_from_actual,
            raw_root_with_online_labels=args.raw_rollout_root,
            overwrite=args.overwrite,
        )
        print(json.dumps(gres, indent=2))


if __name__ == "__main__":
    main()
