#!/usr/bin/env python
"""Operator-driven subtask selection for eval rollouts.

The subtask generation head is untrained (``subtask_loss_weight`` is 0), so at eval
the current step is fed live by the operator instead of decoded. ``cfg.policy.
eval_subtasks`` is the rollout's script: the steps in order, free text. The console
walks it with two global keys, ``n`` (next) and ``b`` (back), and the entry under the
cursor is latched into ``RTCSharedState``; the inference worker renders it as the
prompt's "The current step is ..." clause on its next cycle. An episode starts on
(and resets to) the first entry, the cursor clamps at both ends, and a different
order is a config edit. ``r`` latches ``cfg.policy.eval_home_subtask`` over the
current entry at any point without moving the cursor, so the next ``n``/``b``
continues the script from where it was.

Each entry can also carry prompt metadata, ``cfg.policy.eval_subtask_precisions`` (1-5)
and ``eval_subtask_contacts`` (contact slugs, annotation/vocab.py), aligned with the script. The step's
precision and contact are latched with it, so n/b/r switch "The precision is N of 5."
and "The contact is ..." together with the step (r uses ``eval_home_precision`` /
``eval_home_contact``). A list left unset keeps that channel off: no clause at all.

``f`` toggles ``RTCSharedState.frozen``: the follower holds its last target, the leader
holds with it, the policy idles and nothing is recorded until the next press. It is
for rearranging the scene mid-episode; the runtime clears it on episode start.

``o`` / ``p`` select resident model 0 / 1 (``inference_alt_checkpoint_path`` loads model 1
beside the primary; default 0). Only accepted while frozen: the unfreeze already resets the
policy and clears the action queue, so the new model starts from a fresh observation.

The listener is a global hook (no terminal focus required) and fires on its own
thread, so neither the 30Hz executor nor the inference thread polls for input.

Entries are free text: one that matches a checkpoint vocabulary string logs its index
on the buffer's canonical ``subtask_index`` column; anything else logs -1, the same
value the generation path uses when a decoded step misses the vocab. Misses are
listed at startup.
"""
import logging
from pathlib import Path

from lerobot.annotation.rebot.motion_labels import motion_phrase
from lerobot.annotation.vocab import code_for, phrase_for

logger = logging.getLogger(__name__)

NEXT_KEY = "n"
BACK_KEY = "b"
HOME_KEY = "r"
FREEZE_KEY = "f"
HAPTICS_KEY = "c"
HAPTICS_ALT_KEY = "h"  # used when caption_include_motion=True claims 'c' for UD-neutral
MODEL_KEYS = {"o": 0, "p": 1}  # resident checkpoint to run; accepted only while frozen
_INDEX_TO_MODEL_KEY = {v: k for k, v in MODEL_KEYS.items()}
# Live 3D motion oracle keys (active when caption_include_motion=True, tap-to-latch per axis):
#   LR (axis 1): a = left (+1),    d = right (-1),    z = LR neutral (0)
#   FB (axis 0): w = forward (+1), s = backward (-1), x = FB neutral (0)
#   UD (axis 2): q = up (+1),      e = down (-1),     c = UD neutral (0)
#   v = all-axes neutral (0, 0, 0). Subtask transitions (n/b/r) reset to the step's default motion.
MOTION_AXIS_KEYS: dict[str, tuple[int, int]] = {
    "a": (1, 1),
    "d": (1, -1),
    "z": (1, 0),
    "w": (0, 1),
    "s": (0, -1),
    "x": (0, 0),
    "q": (2, 1),
    "e": (2, -1),
    "c": (2, 0),
}
MOTION_ALL_NEUTRAL_KEY = "v"
_PHRASE_TO_AXES: dict[str, tuple[int, int, int]] = {
    motion_phrase((fb, lr, ud)): (fb, lr, ud) for fb in (-1, 0, 1) for lr in (-1, 0, 1) for ud in (-1, 0, 1)
}


class SubtaskConsole:
    """Walks ``shared_state.subtask_script`` with n (next) / b (back); r overrides with home."""

    def __init__(
        self,
        script: list[str],
        home: str,
        vocabulary: list[str],
        shared_state,
        metadata: list[dict] | None = None,
        home_metadata: dict | None = None,
    ) -> None:
        """``metadata[i]`` is step i's prompt metadata ({"precision": int, "contact": code}),
        ``home_metadata`` the home step's; None = no per-step metadata."""
        self.shared_state = shared_state
        self.listener = None
        metadata = list(metadata) if metadata is not None else [{} for _ in script]
        indexed = [
            (text, vocabulary.index(text) if text in vocabulary else -1, dict(meta))
            for text, meta in zip(script + [home], metadata + [home_metadata or {}], strict=True)
        ]
        for text, index, _ in indexed:
            if index < 0:
                logger.info("[SUBTASK] %r is not in the checkpoint vocabulary; logs subtask_index -1.", text)
        self.home = indexed[-1]
        self.motion_enabled = any("motion" in entry[2] for entry in indexed)
        shared_state.set_subtask_script(indexed[:-1])

    def start(self) -> None:
        from pynput import keyboard

        self.listener = keyboard.Listener(on_press=self._on_press)
        self.listener.start()
        steps = "\n".join(
            f"  {i + 1}. {_describe(entry)}" for i, entry in enumerate(self.shared_state.subtask_script)
        )
        haptics_key = HAPTICS_ALT_KEY if self.motion_enabled else HAPTICS_KEY
        logger.info(
            "[SUBTASK] Operator console active — generation disabled. [%s] next, [%s] back, [%s] %s, [%s] freeze/unfreeze, [%s] haptics.\n%s",
            NEXT_KEY,
            BACK_KEY,
            HOME_KEY,
            _describe(self.home),
            FREEZE_KEY,
            haptics_key,
            steps,
        )
        if self.motion_enabled:
            logger.info(
                "[MOTION] Latched 3-axis keys active: [a/d/z] left/right/neutral, [w/s/x] forward/backward/neutral, "
                "[q/e/c] up/down/neutral, [%s] all neutral (resets on n/b/r).",
                MOTION_ALL_NEUTRAL_KEY,
            )
        names = self.shared_state.policy_names
        if len(names) > 1:
            logger.info(
                "[MODEL] %s. Freeze (f) first, then select; the swap takes effect on unfreeze.",
                ", ".join(f"[{k}] model {i}: {names[i]}" for k, i in MODEL_KEYS.items() if i < len(names)),
            )

    def stop(self) -> None:
        if self.listener is not None:
            self.listener.stop()
            self.listener = None

    def _on_press(self, key) -> None:
        char = getattr(key, "char", None)
        if char == NEXT_KEY:
            self._move(1)
        elif char == BACK_KEY:
            self._move(-1)
        elif char == HOME_KEY:
            self.shared_state.update_subtask(*self.home)
            cursor = self.shared_state.subtask_cursor
            logger.info("[SUBTASK] %s   (script at %d/%d, n/b resume from there)", _describe(self.home), cursor + 1, len(self.shared_state.subtask_script))
        elif char == FREEZE_KEY:
            frozen = self.shared_state.toggle_freeze()
            logger.info("[FREEZE] %s", "freeze requested" if frozen else "unfreeze requested")
        elif char in MODEL_KEYS:
            logger.info("[MODEL] %s", self.shared_state.select_policy(MODEL_KEYS[char]))
        elif (
            isinstance(char, str)
            and char.lower() == (HAPTICS_ALT_KEY if self.motion_enabled else HAPTICS_KEY)
            and hasattr(self.shared_state, "toggle_contact_haptics")
        ):
            enabled = self.shared_state.toggle_contact_haptics()
            logger.info("[HAPTICS] Contact haptics %s.", "enabled" if enabled else "disabled")
        elif self.motion_enabled and isinstance(char, str) and char.lower() == MOTION_ALL_NEUTRAL_KEY:
            prev = self.shared_state.subtask_metadata_snapshot().get("motion", "neutral")
            phrase = self.shared_state.set_motion_axes(0, 0, 0)
            if phrase != prev:
                logger.info("[MOTION] %s", phrase)
        elif self.motion_enabled and isinstance(char, str) and char.lower() in MOTION_AXIS_KEYS:
            axis, sign = MOTION_AXIS_KEYS[char.lower()]
            prev = self.shared_state.subtask_metadata_snapshot().get("motion", "neutral")
            fb, lr, ud = _PHRASE_TO_AXES.get(prev, (0, 0, 0))
            axes = [fb, lr, ud]
            axes[axis] = sign
            phrase = self.shared_state.set_motion_axes(axes[0], axes[1], axes[2])
            if phrase != prev:
                logger.info("[MOTION] %s", phrase)

    def _move(self, delta: int) -> None:
        cursor = self.shared_state.advance_subtask(delta)
        script = self.shared_state.subtask_script
        if cursor + 1 < len(script):
            following = script[cursor + 1][0]
        elif getattr(self.shared_state, "wrap_subtasks", False) and script:
            following = f"{script[0][0]} (wraps)"
        else:
            following = "end of script"
        logger.info("[SUBTASK] [%d/%d] %s   (next: %s)", cursor + 1, len(script), _describe(script[cursor]), following)


def _describe(entry: tuple) -> str:
    """Step text plus whatever metadata it latches, for the operator log."""
    meta = entry[2] if len(entry) > 2 else {}
    parts = []
    if "precision" in meta:
        parts.append(f"precision {meta['precision']}")
    if "contact" in meta:
        parts.append(f"contact: {phrase_for(meta['contact'])}")
    if "motion" in meta:
        parts.append(f"motion: {meta['motion']}")
    return f"{entry[0]} [{', '.join(parts)}]" if parts else entry[0]


def _short_policy_labels(policy_names: tuple[str, ...] | list[str]) -> list[str]:
    """Compact checkpoint labels for the Rerun subtask panel (e.g. '001600' or 'run/001600')."""
    parsed: list[tuple[str | None, str]] = []
    for raw in policy_names:
        p = Path(raw)
        if p.name == "pretrained_model" and p.parent.parent.name == "checkpoints":
            parsed.append((p.parent.parent.parent.name, p.parent.name))
        else:
            parsed.append((None, p.name or raw))
    runs = {run for run, _ in parsed if run is not None}
    same_run = len(runs) <= 1
    return [step if (same_run or run is None) else f"{run}/{step}" for run, step in parsed]


def subtask_hud_snapshot(shared_state) -> tuple:
    """Copy plain immutable subtask/status fields under ``shared_state.lock`` (no I/O, no inner locks)."""
    with shared_state.lock:
        script = tuple(
            (entry[0], int(entry[1]), tuple(sorted((entry[2] if len(entry) > 2 else {}).items())))
            for entry in shared_state.subtask_script
        )
        cursor = int(shared_state.subtask_cursor)
        current_name = shared_state.current_subtask_name
        current_meta = tuple(sorted((shared_state.current_subtask_metadata or {}).items()))
        frozen = bool(shared_state.frozen)
        intervening = bool(shared_state.is_intervening)
        episode_active = bool(shared_state.episode_active)
        episode_counter = int(shared_state.episode_counter)
        active_policy = int(shared_state.active_policy)
        policy_names = tuple(shared_state.policy_names)
    return (
        script,
        cursor,
        current_name,
        current_meta,
        frozen,
        intervening,
        episode_active,
        episode_counter,
        active_policy,
        policy_names,
    )


def format_subtask_markdown(snapshot: tuple, home_entry: tuple | None = None) -> str:
    """Render a Rerun Markdown document from a ``subtask_hud_snapshot`` tuple."""
    (
        raw_script,
        cursor,
        current_name,
        raw_current_meta,
        frozen,
        intervening,
        episode_active,
        episode_counter,
        active_policy,
        policy_names,
    ) = snapshot
    script = [(name, idx, dict(meta)) for name, idx, meta in raw_script]
    current_meta = dict(raw_current_meta)
    total = len(script)

    if frozen:
        status = f"### ⏸️ FROZEN — Episode {episode_counter + 1}"
    elif intervening:
        status = f"### ✋ TELEOP — Episode {episode_counter + 1}"
    elif episode_active:
        status = f"### 🟢 LIVE — Episode {episode_counter + 1}"
    else:
        status = f"### 🔵 IDLE — Episode {episode_counter + 1} *(press `2` to start)*"

    lines = [status]
    if policy_names:
        labels = _short_policy_labels(policy_names)
        active_idx = min(max(active_policy, 0), len(labels) - 1)
        active_key = _INDEX_TO_MODEL_KEY.get(active_idx, str(active_idx))
        alts = [
            f"`[{_INDEX_TO_MODEL_KEY.get(i, str(i))}] {lbl}`"
            for i, lbl in enumerate(labels)
            if i != active_idx
        ]
        model_line = f"**Model:** `[{active_key}] {labels[active_idx]}`"
        if alts:
            model_line += f" *(alt {', '.join(alts)} — freeze `f` to swap)*"
        lines.append(model_line)

    lines.append("---")

    if not script:
        lines.append(f"# ▶ {current_name or '(none)'}")
        return "\n\n".join(lines)

    cursor = min(max(cursor, 0), total - 1)
    cur_non_motion = {k: v for k, v in current_meta.items() if k != "motion"}
    scr_non_motion = {k: v for k, v in script[cursor][2].items() if k != "motion"}
    home_override = bool(
        current_name is not None
        and (current_name != script[cursor][0] or cur_non_motion != scr_non_motion)
    )
    home_desc = _describe(home_entry) if home_entry is not None else "return home"

    if home_override:
        active_desc = _describe((current_name, -1, current_meta))
        resume_desc = _describe(script[cursor])
        next_idx = min(cursor + 1, total - 1)
        back_idx = max(cursor - 1, 0)
        lines.append(f"# 🏠 [HOME] {active_desc}")
        lines.append(
            "\n".join([
                f"- **Paused at:** `[{cursor + 1}/{total}]` {resume_desc}",
                f"- **On `n`:** `[{next_idx + 1}/{total}]` {_describe(script[next_idx])}",
                f"- **On `b`:** `[{back_idx + 1}/{total}]` {_describe(script[back_idx])}",
            ])
        )
    else:
        active_entry = (script[cursor][0], script[cursor][1], current_meta or script[cursor][2])
        lines.append(f"# ▶ [{cursor + 1}/{total}] {_describe(active_entry)}")
        nav = []
        if cursor + 1 < total:
            nav.append(f"- **Next (`n`):** `[{cursor + 2}/{total}]` {_describe(script[cursor + 1])}")
        else:
            nav.append(f"- **Next (`n`):** *(end of script — press `r` for {home_desc})*")
        if cursor > 0:
            nav.append(f"- **Back (`b`):** `[{cursor}/{total}]` {_describe(script[cursor - 1])}")
        nav.append(f"- **Home (`r`):** {home_desc}")
        lines.append("\n".join(nav))

    if "motion" in current_meta:
        fb, lr, ud = _PHRASE_TO_AXES.get(str(current_meta["motion"]), (0, 0, 0))
        lr_lbl = "**left**" if lr > 0 else ("**right**" if lr < 0 else "neutral")
        fb_lbl = "**forward**" if fb > 0 else ("**backward**" if fb < 0 else "neutral")
        ud_lbl = "**up**" if ud > 0 else ("**down**" if ud < 0 else "neutral")
        lines.append(
            f"**Motion:** `{current_meta['motion']}` — "
            f"LR (`a/d/z`): {lr_lbl} · FB (`w/s/x`): {fb_lbl} · UD (`q/e/c`): {ud_lbl} · `[v]` all neutral"
        )

    lines.append("---")
    checklist = ["**Script**"]
    for i, entry in enumerate(script):
        desc = _describe(entry)
        if i == cursor and home_override:
            checklist.append(f"- **⏸ [{i + 1}/{total}] {desc}** *(paused)*")
        elif i == cursor:
            checklist.append(f"- **▶ [{i + 1}/{total}] {desc}**")
        elif i < cursor:
            checklist.append(f"- ✓ `[{i + 1}/{total}]` {desc}")
        else:
            checklist.append(f"- `[{i + 1}/{total}]` {desc}")
    lines.append("\n".join(checklist))
    lines.append("---")
    legend = "`[n]` next · `[b]` back · `[r]` home · `[f]` freeze"
    if "motion" in current_meta:
        legend += " · `[a/d/z w/s/x q/e/c v]` motion"
    if len(policy_names) > 1:
        legend += " · `[o/p]` swap model"
    lines.append(legend)
    return "\n\n".join(lines)


def script_metadata(policy_cfg) -> tuple[list[dict], dict]:
    """Per-step and home prompt metadata from the policy config. Only channels whose
    list (or caption_include_motion) is set contribute a key (precision int, contact code, motion phrase)."""
    script = getattr(policy_cfg, "eval_subtasks", None) or []
    precisions = getattr(policy_cfg, "eval_subtask_precisions", None)
    contacts = getattr(policy_cfg, "eval_subtask_contacts", None)
    motions = getattr(policy_cfg, "eval_subtask_motions", None)
    inc_motion = bool(getattr(policy_cfg, "caption_include_motion", False))
    steps: list[dict] = [{} for _ in script]
    home: dict = {}
    if precisions is not None:
        for meta, precision in zip(steps, precisions, strict=True):
            meta["precision"] = int(precision)
        home["precision"] = int(policy_cfg.eval_home_precision)
    if contacts is not None:
        for meta, slug in zip(steps, contacts, strict=True):
            meta["contact"] = code_for(slug)
        home["contact"] = code_for(policy_cfg.eval_home_contact)
    if motions is not None:
        for meta, phrase in zip(steps, motions, strict=True):
            meta["motion"] = str(phrase)
        home["motion"] = str(getattr(policy_cfg, "eval_home_motion", "neutral"))
    elif inc_motion:
        default_motion = str(getattr(policy_cfg, "eval_motion", "neutral"))
        for meta in steps:
            meta["motion"] = default_motion
        home["motion"] = str(getattr(policy_cfg, "eval_home_motion", default_motion))
    return steps, home


def make_subtask_console(cfg, trainer, preprocessor, shared_state) -> SubtaskConsole | None:
    """Build the console when ``cfg.policy.eval_subtasks`` is set, else None."""
    script = getattr(cfg.policy, "eval_subtasks", None)
    if not script:
        return None
    metadata, home_metadata = script_metadata(cfg.policy)
    return SubtaskConsole(
        script,
        cfg.policy.eval_home_subtask,
        trainer.subtask_vocabulary(preprocessor),
        shared_state,
        metadata=metadata,
        home_metadata=home_metadata,
    )
