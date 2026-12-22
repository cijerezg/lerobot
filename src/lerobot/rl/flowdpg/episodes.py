"""Chained unit-episode MDP and time-consistent negative reward builder for ReBot Lego datasets.

Design highlights:
* Consecutive ``sub_episodes`` on the same piece where the earlier attempt failed (``placed == False``) chain
  into one continuous RL episode so the critic observes ``mistake -> stage rollback -> recovery -> placement``.
* Truncated session/file tails (unplaced units with ``mistake_types == ""`` hitting the recording end or
  aborting an open-jaw ``approach`` straight into ``return home``) are marked ``truncated = True`` rather than
  penalized with ``V_fail``.
* Pure stage-progress negative reward (``mistakes.parquet`` and ``quality_high.parquet`` are 100% omitted from
  both the prompt and the reward, kept purely as held-out evaluation diagnostics):
    ``r_t = rate(t) * (1 - gamma)``
  so burning ``-1.00 / s`` forever sums to ``-1.00`` identically, ``placed == True`` stops the burn at ``0.00``,
  and give-up failure assigns ``V_fail = -1.00`` (time-consistent fixed point with zero early-quit incentive).
* Tracks an explicit ``is_holding`` boolean state machine per episode to distinguish pre-release ``adjust``
  (``-0.70 / s``) from post-release ``adjust`` (``-0.40 / s``) even across multi-attempt rollbacks.
* Also precomputes physics-valid half-speed time-dilation targets ``(half_chunk_return, half_next_index)`` for
  interior transitions so the critic receives multi-action gradient supervision at identical states ``s_t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RewardMode = Literal["stage_graded", "uniform"]

STAGE_RATES_DEFAULT: dict[str, float] = {
    "approach": -1.00,
    "reposition": -1.00,
    "grasp": -0.85,
    "move": -0.70,
    "adjust_holding": -0.70,
    "release": -0.55,
    "adjust_released": -0.40,
    "push in": -0.40,
}

_SUFFIX_RE = re.compile(
    r"(?:\s+(?:(?:north|south|east|west|northeast|northwest|southeast|southwest)(?:\s+of\s+the\s+green\s+board)?|on\s+the\s+green\s+board))?"
    r"(?:\s+along\s+(?:long|short)\s+side)?$"
)


def subtask_verb(subtask: str) -> str:
    """Canonical stage verb from a Lego subtask string."""
    s = subtask.strip()
    if s.startswith("push in ") or s == "push in":
        return "push in"
    if s.startswith("return home") or s.startswith("return to home"):
        return "return home"
    for verb in ("approach", "reposition", "grasp", "move", "adjust", "release"):
        if s == verb or s.startswith(verb + " "):
            return verb
    raise ValueError(f"Unrecognized Lego subtask verb in {subtask!r}")


def strip_approach_grasp_suffix(subtask: str) -> str:
    """Strip optional board-compass / orientation suffixes from ``approach`` / ``grasp`` subtasks.

    Example:
        ``'approach brown 2x2 west of the green board along short side'`` -> ``'approach brown 2x2'``
    Leaves ``move ... to (x, y)``, ``adjust``, ``release``, ``push in``, and ``return home`` untouched.
    """
    s = subtask.strip()
    if not (s.startswith("approach ") or s.startswith("grasp ")):
        return s
    verb, rest = s.split(" ", 1)
    cleaned = _SUFFIX_RE.sub("", rest).strip()
    return f"{verb} {cleaned}" if cleaned else s


def render_critic_caption(
    task: str,
    subtask: str,
    *,
    drop_location_suffix: bool = False,
    speed: str | None = None,
    motion: str | None = None,
) -> str:
    """Causal critic prompt: strictly omits ``quality`` and ``mistake`` clauses (and ``speed``/``motion`` by default)."""
    step_txt = strip_approach_grasp_suffix(subtask) if drop_location_suffix else subtask.strip()
    parts = [f"The task is to {task.strip()}.", f"The current step is {step_txt}."]
    if speed is not None:
        parts.append(f"The speed is {speed}.")
    if motion is not None:
        parts.append(f"The motion is {motion}.")
    return " ".join(parts)


def _normalize_piece_name(piece: str) -> str:
    """Base piece name without trailing compass/orientation tags for retry matching."""
    return _SUFFIX_RE.sub("", piece.strip()).strip()


_WRONG_SUBTASK_OUTCOMES = frozenset({"wrong_target", "wrong_piece", "wrong_subtask"})


def _is_wrong_subtask_row(row: dict) -> bool:
    outcome = str(row.get("outcome", "")).strip()
    if outcome in _WRONG_SUBTASK_OUTCOMES:
        return True
    mtypes = {t.strip() for t in str(row.get("mistake_types", "")).split(",") if t.strip()}
    return bool(mtypes & _WRONG_SUBTASK_OUTCOMES)


@dataclass(frozen=True)
class ChainedEpisode:
    root_name: str
    chained_index: int
    recording_episode_index: int
    unit_indices: tuple[int, ...]
    from_index: int  # inclusive global dataset frame index
    to_index: int  # exclusive global dataset frame index
    piece: str
    target_coords: str
    placed: bool
    truncated: bool
    had_mistake_annot: bool  # strictly for held-out audit reporting
    mistake_types_annot: str  # strictly for held-out audit reporting
    wrong_subtask: bool = False
    first_swapped_index: int | None = None

    @property
    def num_frames(self) -> int:
        return self.to_index - self.from_index

    @property
    def num_attempts(self) -> int:
        return len(self.unit_indices)

    @property
    def category(self) -> str:
        if self.truncated:
            return "truncated"
        if self.placed:
            return "recovery_success" if (self.num_attempts > 1 or self.had_mistake_annot) else "clean_success"
        if self.wrong_subtask:
            return "wrong_subtask_failure"
        return "give_up_failure"


@dataclass
class RootTransitions:
    root: Path
    num_frames: int
    chunk_size: int
    fps: float
    discount_per_sec: float
    gamma_frame: float
    v_fail: float
    v_wrong: float
    reward_mode: RewardMode
    episodes: list[ChainedEpisode]
    # Per-frame arrays of length ``num_frames``:
    episode_id: np.ndarray  # int32, -1 outside chained brick episodes (e.g. return home)
    recording_episode: np.ndarray  # int32, physical video episode_index
    recording_ep_start: np.ndarray  # int32, first global frame of physical recording episode
    recording_ep_end: np.ndarray  # int32, last global frame (inclusive) of physical recording episode
    subtask_index: np.ndarray  # int32, local subtask index into subtasks_list
    task_index: np.ndarray  # int32, local task index into tasks_list
    stage_code: np.ndarray  # int8: -1=none, 0=approach/repos, 1=grasp, 2=move/adj_hold, 3=release, 4=adj_rel/push
    burn_rate: np.ndarray  # float32 per-second rate in [-1.0, -0.4] (0.0 outside episodes)
    frame_reward: np.ndarray  # float32 r_t = burn_rate * (1 - gamma_frame)
    valid_anchor: np.ndarray  # bool: True iff frame is a valid TD training anchor
    chunk_valid_steps: np.ndarray  # int32 n_t in 1..chunk_size (0 if invalid)
    chunk_return: np.ndarray  # float32 R_t = sum_{k < n_t} gamma^k r_{t+k}
    bootstrap: np.ndarray  # float32 gamma^chunk_size on interior, 0.0 on terminal
    terminal_value: np.ndarray  # float32 0.0 on interior / placed success, gamma^{n_t} * v_fail on give-up failure
    next_index: np.ndarray  # int32 t + chunk_size on interior (t on terminal)
    is_terminal: np.ndarray  # bool: True iff episode terminates within [t, t + chunk_size)
    return_to_go: np.ndarray  # float32 exact empirical G_t (NaN on truncated / non-episode frames)
    # In-state half-speed time-dilation counterfactuals (valid on interior anchors):
    half_speed_valid: np.ndarray  # bool
    half_chunk_return: np.ndarray  # float32 \tilde{R}_t^{(0.5)}
    half_next_index: np.ndarray  # int32 t + chunk_size // 2
    # Held-out diagnostic arrays (NEVER fed to model or reward):
    annot_mistake: np.ndarray  # bool from meta/mistakes.parquet
    annot_quality_high: np.ndarray  # bool from meta/quality_high.parquet
    subtasks_list: list[str]
    tasks_list: list[str]


def _read_root_tables(root_path: Path) -> tuple[pd.DataFrame, dict, dict, list[str], list[str]]:
    meta = root_path / "meta"
    data_files = sorted(root_path.glob("data/*/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data/*/*.parquet files under {root_path}")
    cols = ["index", "episode_index", "task_index"]
    schema_names = set(pq.read_schema(data_files[0]).names)
    if "subtask_index" in schema_names:
        cols.append("subtask_index")
    frames_df = pd.concat((pd.read_parquet(f, columns=cols) for f in data_files)).sort_values("index").reset_index(drop=True)

    sub_ep = pq.read_table(meta / "sub_episodes.parquet").to_pydict()
    ep_meta = pq.read_table(meta / "episode_metadata.parquet").to_pydict()

    subtasks_tbl = pq.read_table(meta / "subtasks.parquet").to_pydict()
    max_sub_idx = max(int(i) for i in subtasks_tbl["subtask_index"])
    subtasks_list = [""] * (max_sub_idx + 1)
    for idx, txt in zip(subtasks_tbl["subtask_index"], subtasks_tbl["subtask"], strict=True):
        subtasks_list[int(idx)] = str(txt)

    tasks_path = meta / "tasks.parquet"
    if tasks_path.exists():
        tasks_tbl = pq.read_table(tasks_path).to_pydict()
        if "task_index" in tasks_tbl and "task" in tasks_tbl:
            max_t_idx = max(int(i) for i in tasks_tbl["task_index"])
            tasks_list = [""] * (max_t_idx + 1)
            for idx, txt in zip(tasks_tbl["task_index"], tasks_tbl["task"], strict=True):
                tasks_list[int(idx)] = str(txt)
        else:
            # pandas-indexed parquet where task string is the index and task_index is column
            df_t = pd.read_parquet(tasks_path)
            if "task_index" in df_t.columns:
                max_t_idx = int(df_t["task_index"].max())
                tasks_list = [""] * (max_t_idx + 1)
                for txt, row in df_t.iterrows():
                    tasks_list[int(row["task_index"])] = str(txt)
            else:
                tasks_list = ["build on the green board"]
    else:
        tasks_list = ["build on the green board"]

    return frames_df, sub_ep, ep_meta, subtasks_list, tasks_list


def build_chained_episodes(
    root: str | Path,
    *,
    max_retry_gap_frames: int = 90,
) -> list[ChainedEpisode]:
    """Construct chained brick-placement episodes from ``meta/sub_episodes.parquet`` + ``episode_metadata.parquet``."""
    root_path = Path(root)
    _, sub_ep, ep_meta, _, _ = _read_root_tables(root_path)

    # Recording episode bounds and per-episode ordered subtask segments.
    ep_max_frame: dict[int, int] = {}
    ep_segments: dict[int, list[tuple[int, int, str]]] = {}
    for e_idx, f_start, f_end, sub_txt in zip(
        ep_meta["episode_index"],
        ep_meta["from_index"],
        ep_meta["to_index"],
        ep_meta["subtask"],
        strict=True,
    ):
        ep_i = int(e_idx)
        ep_max_frame[ep_i] = max(ep_max_frame.get(ep_i, 0), int(f_end))
        ep_segments.setdefault(ep_i, []).append((int(f_start), int(f_end), str(sub_txt)))
    for segs in ep_segments.values():
        segs.sort(key=lambda x: x[0])

    by_rec_ep: dict[int, list[dict]] = {}
    n_units = len(sub_ep["unit_index"])
    for i in range(n_units):
        row = {k: sub_ep[k][i] for k in sub_ep}
        by_rec_ep.setdefault(int(row["episode_index"]), []).append(row)

    chained: list[ChainedEpisode] = []
    for rec_ep, units in sorted(by_rec_ep.items()):
        units.sort(key=lambda u: int(u["from_index"]))
        groups: list[list[dict]] = []
        for u in units:
            if not groups:
                groups.append([u])
                continue
            prev = groups[-1][-1]
            gap = int(u["from_index"]) - int(prev["to_index"])
            same_piece = _normalize_piece_name(str(u["piece"])) == _normalize_piece_name(str(prev["piece"]))
            either_wrong = _is_wrong_subtask_row(prev) or _is_wrong_subtask_row(u)
            if (not either_wrong) and (not bool(prev["placed"])) and same_piece and 0 <= gap <= max_retry_gap_frames:
                groups[-1].append(u)
            else:
                groups.append([u])

        rec_end = ep_max_frame.get(rec_ep, 0)
        segs = ep_segments.get(rec_ep, [])
        for grp in groups:
            f_lo = int(grp[0]["from_index"])
            f_hi = int(grp[-1]["to_index"])
            placed = bool(grp[-1]["placed"])
            wrong_subtask = (not placed) and any(_is_wrong_subtask_row(u) for u in grp)
            raw_fsi = grp[-1].get("first_swapped_index", None)
            first_swapped_idx = int(raw_fsi) if (raw_fsi is not None and not pd.isna(raw_fsi) and int(raw_fsi) >= 0) else None
            all_mtypes = ", ".join(str(u.get("mistake_types", "")).strip() for u in grp if str(u.get("mistake_types", "")).strip())
            had_mistake = any(bool(u.get("had_mistake", False)) for u in grp) and (placed or bool(all_mtypes))
            # Check for non-failure truncations on unplaced units without recorded mistake_types:
            truncated = False
            if not placed and not wrong_subtask and not all_mtypes:
                if f_hi >= rec_end:
                    # Recording file ended mid-attempt (e.g. val ep=0 [2748:2937]).
                    truncated = True
                else:
                    # Session-end open-jaw approach abort straight into return home (e.g. lego1 ep=2 u=6, lego3 ep=0 u=5).
                    overlapping = [s_txt for (s_lo, s_hi, s_txt) in segs if s_hi > f_lo and s_lo < f_hi]
                    following = [s_txt for (s_lo, s_hi, s_txt) in segs if s_lo >= f_hi]
                    only_approach = bool(overlapping) and all(subtask_verb(s) == "approach" for s in overlapping)
                    followed_by_home = (not following) or subtask_verb(following[0]) == "return home"
                    if only_approach and followed_by_home:
                        truncated = True

            target_coords = ""
            for u in reversed(grp):
                tc = str(u.get("target_coords", "")).strip()
                if tc:
                    target_coords = tc
                    break

            chained.append(
                ChainedEpisode(
                    root_name=root_path.name,
                    chained_index=len(chained),
                    recording_episode_index=rec_ep,
                    unit_indices=tuple(int(u["unit_index"]) for u in grp),
                    from_index=f_lo,
                    to_index=f_hi,
                    piece=str(grp[-1]["piece"]),
                    target_coords=target_coords,
                    placed=placed,
                    truncated=truncated,
                    had_mistake_annot=bool(all_mtypes) or (placed and any(bool(u.get("had_mistake", False)) for u in grp)),
                    mistake_types_annot=all_mtypes,
                    wrong_subtask=wrong_subtask,
                    first_swapped_index=first_swapped_idx,
                )
            )
    return chained


def compute_root_transitions(
    root: str | Path,
    *,
    chunk_size: int = 60,
    fps: float = 30.0,
    discount_per_sec: float = 0.96,
    v_fail: float = -1.00,
    v_wrong: float = -0.65,
    reward_mode: RewardMode = "stage_graded",
    stage_rates: dict[str, float] | None = None,
    max_retry_gap_frames: int = 90,
) -> RootTransitions:
    """Build per-frame negative stage-progress rewards, chunk Bellman targets, and held-out diagnostic flags."""
    if chunk_size < 2 or chunk_size % 2 != 0:
        raise ValueError(f"chunk_size must be a positive even integer >= 2, got {chunk_size}")
    if not (0.0 < discount_per_sec < 1.0):
        raise ValueError(f"discount_per_sec must be in (0, 1), got {discount_per_sec}")

    root_path = Path(root)
    frames_df, _, ep_meta, subtasks_list, tasks_list = _read_root_tables(root_path)
    episodes = build_chained_episodes(root_path, max_retry_gap_frames=max_retry_gap_frames)
    n_frames = len(frames_df)

    rates = dict(STAGE_RATES_DEFAULT if stage_rates is None else stage_rates)
    gamma = float(discount_per_sec ** (1.0 / fps))
    one_minus_gamma = 1.0 - gamma

    rec_ep = frames_df["episode_index"].to_numpy(dtype=np.int32)
    starts = np.flatnonzero(np.diff(rec_ep, prepend=rec_ep[0] - 1))
    ends = np.append(starts[1:], n_frames) - 1
    lengths = ends - starts + 1
    rec_ep_start = np.repeat(starts, lengths).astype(np.int32)
    rec_ep_end = np.repeat(ends, lengths).astype(np.int32)

    task_idx = frames_df["task_index"].to_numpy(dtype=np.int32)
    if "subtask_index" in frames_df.columns:
        subtask_idx = frames_df["subtask_index"].to_numpy(dtype=np.int32)
    else:
        sub_to_id = {txt: i for i, txt in enumerate(subtasks_list)}
        subtask_idx = np.full(n_frames, -1, dtype=np.int32)
        for f_lo, f_hi, s_txt in zip(ep_meta["from_index"], ep_meta["to_index"], ep_meta["subtask"], strict=True):
            subtask_idx[int(f_lo) : int(f_hi)] = sub_to_id[str(s_txt)]
    if (subtask_idx < 0).any():
        raise ValueError(f"{root_path}: {int((subtask_idx < 0).sum())} frames missing subtask_index")

    verbs_by_sub_id = [subtask_verb(s) if s else "" for s in subtasks_list]

    episode_id = np.full(n_frames, -1, dtype=np.int32)
    stage_code = np.full(n_frames, -1, dtype=np.int8)
    burn_rate = np.zeros(n_frames, dtype=np.float32)
    frame_reward = np.zeros(n_frames, dtype=np.float32)
    valid_anchor = np.zeros(n_frames, dtype=bool)
    chunk_valid_steps = np.zeros(n_frames, dtype=np.int32)
    chunk_return = np.zeros(n_frames, dtype=np.float32)
    bootstrap = np.zeros(n_frames, dtype=np.float32)
    terminal_value = np.zeros(n_frames, dtype=np.float32)
    next_index = np.arange(n_frames, dtype=np.int32)
    is_terminal = np.zeros(n_frames, dtype=bool)
    return_to_go = np.full(n_frames, np.nan, dtype=np.float32)

    half_h = chunk_size // 2
    half_speed_valid = np.zeros(n_frames, dtype=bool)
    half_chunk_return = np.zeros(n_frames, dtype=np.float32)
    half_next_index = np.arange(n_frames, dtype=np.int32)

    gamma_powers = (gamma ** np.arange(chunk_size, dtype=np.float64)).astype(np.float64)
    gamma_h = float(gamma ** chunk_size)

    for ep in episodes:
        lo, hi = ep.from_index, ep.to_index
        episode_id[lo:hi] = ep.chained_index

        # Per-frame stage machine within this chained episode.
        is_holding = False
        for t in range(lo, hi):
            v = verbs_by_sub_id[int(subtask_idx[t])]
            if v in ("approach", "reposition", "return home"):
                is_holding = False
                sc = 0
                r_sec = rates["approach"] if v != "reposition" else rates["reposition"]
            elif v == "grasp":
                is_holding = True
                sc = 1
                r_sec = rates["grasp"]
            elif v == "move":
                is_holding = True
                sc = 2
                r_sec = rates["move"]
            elif v == "adjust":
                sc = 2 if is_holding else 4
                r_sec = rates["adjust_holding"] if is_holding else rates["adjust_released"]
            elif v == "release":
                is_holding = False
                sc = 3
                r_sec = rates["release"]
            elif v == "push in":
                is_holding = False
                sc = 4
                r_sec = rates["push in"]
            else:
                raise ValueError(f"{root_path} frame {t}: unexpected verb {v!r}")

            if reward_mode == "uniform":
                r_sec = -1.00

            stage_code[t] = sc
            burn_rate[t] = float(r_sec)
            frame_reward[t] = float(r_sec * one_minus_gamma)

        # Exact empirical return-to-go G_t on non-truncated episodes.
        ep_term_fail = float(v_wrong) if ep.wrong_subtask else float(v_fail)
        if not ep.truncated:
            g_acc = 0.0 if ep.placed else ep_term_fail
            for t in range(hi - 1, lo - 1, -1):
                g_acc = float(frame_reward[t]) + gamma * g_acc
                return_to_go[t] = g_acc

        # Chunk Bellman transitions across [lo, hi).
        ep_r = frame_reward[lo:hi].astype(np.float64)
        ep_len = hi - lo
        for rel_t in range(ep_len):
            t = lo + rel_t
            rem = ep_len - rel_t
            if rem > chunk_size:
                # Strictly interior chunk: s_{t + chunk_size} lies inside the same chained episode.
                valid_anchor[t] = True
                chunk_valid_steps[t] = chunk_size
                chunk_return[t] = float(np.dot(gamma_powers, ep_r[rel_t : rel_t + chunk_size]))
                bootstrap[t] = gamma_h
                terminal_value[t] = 0.0
                next_index[t] = t + chunk_size
                is_terminal[t] = False

                # Physics-valid half-speed time-dilation counterfactual: stretches [t, t + half_h) over chunk_size steps.
                half_speed_valid[t] = True
                dilated_r = np.repeat(ep_r[rel_t : rel_t + half_h], 2)
                half_chunk_return[t] = float(np.dot(gamma_powers, dilated_r))
                half_next_index[t] = t + half_h
            else:
                # Episode boundary falls at or inside [t, t + chunk_size].
                if ep.truncated:
                    valid_anchor[t] = False
                    continue
                if ep.wrong_subtask and ep.first_swapped_index is not None and t < ep.first_swapped_index:
                    # Chunk starts before the swapped subtask caption begins AND hits terminal failure without
                    # bootstrapping through the swapped caption; omit so identical pre-swap captions stay consistent.
                    valid_anchor[t] = False
                    continue
                valid_anchor[t] = True
                chunk_valid_steps[t] = rem
                chunk_return[t] = float(np.dot(gamma_powers[:rem], ep_r[rel_t : rel_t + rem]))
                bootstrap[t] = 0.0
                terminal_value[t] = 0.0 if ep.placed else float((gamma ** rem) * ep_term_fail)
                next_index[t] = t
                is_terminal[t] = True

    # Held-out diagnostic annotations (never used by prompt or reward).
    annot_mistake = np.zeros(n_frames, dtype=bool)
    mistakes_path = root_path / "meta" / "mistakes.parquet"
    if mistakes_path.exists():
        m_tbl = pq.read_table(mistakes_path).to_pydict()
        for f_lo, f_hi, flag in zip(m_tbl["from_index"], m_tbl["to_index"], m_tbl["mistake"], strict=True):
            if flag:
                annot_mistake[int(f_lo) : min(int(f_hi), n_frames)] = True

    annot_quality_high = np.zeros(n_frames, dtype=bool)
    qual_path = root_path / "meta" / "quality_high.parquet"
    if qual_path.exists():
        q_tbl = pq.read_table(qual_path).to_pydict()
        for f_lo, f_hi, flag in zip(q_tbl["from_index"], q_tbl["to_index"], q_tbl["high"], strict=True):
            if flag:
                annot_quality_high[int(f_lo) : min(int(f_hi), n_frames)] = True

    return RootTransitions(
        root=root_path,
        num_frames=n_frames,
        chunk_size=chunk_size,
        fps=fps,
        discount_per_sec=discount_per_sec,
        gamma_frame=gamma,
        v_fail=v_fail,
        v_wrong=v_wrong,
        reward_mode=reward_mode,
        episodes=episodes,
        episode_id=episode_id,
        recording_episode=rec_ep,
        recording_ep_start=rec_ep_start,
        recording_ep_end=rec_ep_end,
        subtask_index=subtask_idx,
        task_index=task_idx,
        stage_code=stage_code,
        burn_rate=burn_rate,
        frame_reward=frame_reward,
        valid_anchor=valid_anchor,
        chunk_valid_steps=chunk_valid_steps,
        chunk_return=chunk_return,
        bootstrap=bootstrap,
        terminal_value=terminal_value,
        next_index=next_index,
        is_terminal=is_terminal,
        return_to_go=return_to_go,
        half_speed_valid=half_speed_valid,
        half_chunk_return=half_chunk_return,
        half_next_index=half_next_index,
        annot_mistake=annot_mistake,
        annot_quality_high=annot_quality_high,
        subtasks_list=subtasks_list,
        tasks_list=tasks_list,
    )
