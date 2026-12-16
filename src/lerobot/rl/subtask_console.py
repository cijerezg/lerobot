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
import os
import sys
from pathlib import Path

from lerobot.annotation.vocab import code_for, phrase_for

logger = logging.getLogger(__name__)

NEXT_KEY = "n"
BACK_KEY = "b"
HOME_KEY = "r"
FREEZE_KEY = "f"
MODEL_KEYS = {"o": 0, "p": 1}  # resident checkpoint to run; accepted only while frozen
_INDEX_TO_MODEL_KEY = {v: k for k, v in MODEL_KEYS.items()}


def _short_policy_labels(policy_names: list[str]) -> list[str]:
    """Compact checkpoint labels for the HUD header (e.g. '001600' or 'run/001600')."""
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


class _LiveConsoleHandler(logging.Handler):
    """Routes console log lines above an active ``rich.live.Live`` pinned HUD."""

    def __init__(self, live, console, template: logging.Handler) -> None:
        super().__init__(level=template.level)
        self._live = live
        self._console = console
        self.setFormatter(template.formatter)
        for flt in template.filters:
            self.addFilter(flt)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            with self._live._lock:
                self._console.out(msg, highlight=False)
        except Exception:
            self.handleError(record)


class _SubtaskHud:
    """Dynamic Rich renderable pinned at the bottom of the terminal during rollouts."""

    def __init__(self, shared_state, home_entry: tuple, action_queue=None) -> None:
        self.shared_state = shared_state
        self.home_entry = home_entry
        self.action_queue = action_queue

    def __rich__(self):
        from rich.panel import Panel
        from rich.text import Text

        shared = self.shared_state
        with shared.lock:
            script = list(shared.subtask_script)
            cursor = shared.subtask_cursor
            current_name = shared.current_subtask_name
            current_meta = dict(shared.current_subtask_metadata)
            frozen = bool(shared.frozen)
            intervening = bool(shared.is_intervening)
            episode_active = bool(shared.episode_active)
            episode_counter = int(shared.episode_counter)
            current_step = int(shared.current_step)
            active_policy = int(shared.active_policy)
            policy_names = list(shared.policy_names)

        total = len(script)
        width = max(2, len(str(total)))
        qsize = self.action_queue.qsize() if self.action_queue is not None else None

        if frozen:
            badge_text, badge_style, border_style, pill_style = (
                "⏸ FROZEN",
                "bold bright_yellow",
                "bright_yellow",
                "bold black on bright_yellow",
            )
        elif intervening:
            badge_text, badge_style, border_style, pill_style = (
                "✋ TELEOP",
                "bold bright_cyan",
                "bright_cyan",
                "bold black on bright_cyan",
            )
        elif episode_active:
            badge_text, badge_style, border_style, pill_style = (
                "● LIVE",
                "bold bright_green",
                "bright_green",
                "bold black on bright_green",
            )
        else:
            badge_text, badge_style, border_style, pill_style = (
                "○ IDLE",
                "bold bright_blue",
                "blue",
                "bold white on blue",
            )

        title = Text()
        title.append(badge_text, style=badge_style)
        title.append(f"  ep {episode_counter + 1} · step {current_step}", style="white")
        if policy_names:
            labels = _short_policy_labels(policy_names)
            active_idx = min(max(active_policy, 0), len(labels) - 1)
            active_key = _INDEX_TO_MODEL_KEY.get(active_idx, str(active_idx))
            title.append("  │  Model: ", style="dim")
            title.append(f"[{active_key}] {labels[active_idx]}", style="bold bright_white")
            alts = [
                f"[{_INDEX_TO_MODEL_KEY.get(i, str(i))}] {lbl}"
                for i, lbl in enumerate(labels)
                if i != active_idx
            ]
            if alts:
                title.append(f" (alt {', '.join(alts)})", style="dim")
        if qsize is not None:
            title.append(f"  │  Queue: {qsize}", style="dim")

        home_override = bool(
            script
            and current_name is not None
            and (current_name != script[cursor][0] or current_meta != (script[cursor][2] if len(script[cursor]) > 2 else {}))
        )

        body = Text()
        if not script:
            body.append(" ▶ NOW   ", style=pill_style)
            body.append(f"  {current_name or '(none)'}", style="bold bright_white")
        elif home_override:
            active_desc = _describe((current_name, -1, current_meta))
            resume_desc = _describe(script[cursor])
            next_idx = min(cursor + 1, total - 1)
            back_idx = max(cursor - 1, 0)
            body.append(f"   at    [{cursor + 1:>{width}}/{total}]  {resume_desc}\n", style="dim")
            body.append(" ▶ NOW   ", style="bold black on bright_magenta")
            body.append(f" [HOME]   {active_desc}  (override; n/b resumes script)\n", style="bold bright_white")
            body.append(" → NEXT  ", style="bold bright_cyan")
            body.append(f" [{next_idx + 1:>{width}}/{total}]  {_describe(script[next_idx])}  (on [n])\n", style="bold bright_cyan")
            body.append(f"   back  [{back_idx + 1:>{width}}/{total}]  {_describe(script[back_idx])}  (on [b])", style="dim")
        else:
            if cursor > 0:
                body.append(f"   prev  [{cursor:>{width}}/{total}]  {_describe(script[cursor - 1])}\n", style="dim")
            else:
                body.append(f"   prev  [{'—':>{width * 2 + 1}}]  (start of script)\n", style="dim")

            body.append(" ▶ NOW   ", style=pill_style)
            body.append(f" [{cursor + 1:>{width}}/{total}]  ", style=badge_style)
            body.append(f"{_describe(script[cursor])}\n", style="bold bright_white")

            if cursor + 1 < total:
                body.append(" → NEXT  ", style="bold bright_cyan")
                body.append(f" [{cursor + 2:>{width}}/{total}]  ", style="cyan")
                body.append(f"{_describe(script[cursor + 1])}\n", style="bold bright_cyan")
            else:
                body.append(" → NEXT  ", style="dim")
                body.append(f" [{'—':>{width * 2 + 1}}]  (end of script — press [r] for {self.home_entry[0]})\n", style="dim")

            if cursor + 2 < total:
                body.append(f"   then  [{cursor + 3:>{width}}/{total}]  {_describe(script[cursor + 2])}", style="dim")
            else:
                body.append(f"   then  [{'—':>{width * 2 + 1}}]  —", style="dim")

        legend = f"[{NEXT_KEY}] next · [{BACK_KEY}] back · [{HOME_KEY}] {self.home_entry[0]} · [{FREEZE_KEY}] freeze/unfreeze"
        if len(policy_names) > 1:
            legend += " · [o/p] swap model (while frozen)"
        subtitle = Text(legend, style="dim")

        return Panel(
            body,
            title=title,
            title_align="left",
            subtitle=subtitle,
            subtitle_align="left",
            border_style=border_style,
            padding=(0, 1),
        )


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
        action_queue=None,
        hud: bool | None = None,
        hud_console=None,
    ) -> None:
        """``metadata[i]`` is step i's prompt metadata ({"precision": int, "contact": code}),
        ``home_metadata`` the home step's; None = no per-step metadata."""
        self.shared_state = shared_state
        self.action_queue = action_queue
        self.listener = None
        self._hud_enabled = (
            (sys.stderr.isatty() and os.environ.get("LEROBOT_SUBTASK_HUD", "1") != "0")
            if hud is None
            else bool(hud)
        )
        self._hud_console = hud_console
        self._live = None
        self._swapped_handlers: list[tuple[logging.Logger, logging.Handler, logging.Handler]] = []
        metadata = list(metadata) if metadata is not None else [{} for _ in script]
        indexed = [
            (text, vocabulary.index(text) if text in vocabulary else -1, dict(meta))
            for text, meta in zip(script + [home], metadata + [home_metadata or {}], strict=True)
        ]
        for text, index, _ in indexed:
            if index < 0:
                logger.info("[SUBTASK] %r is not in the checkpoint vocabulary; logs subtask_index -1.", text)
        self.home = indexed[-1]
        shared_state.set_subtask_script(indexed[:-1])

    def start(self) -> None:
        from pynput import keyboard

        self.listener = keyboard.Listener(on_press=self._on_press)
        self.listener.start()
        steps = "\n".join(
            f"  {i + 1}. {_describe(entry)}" for i, entry in enumerate(self.shared_state.subtask_script)
        )
        logger.info(
            "[SUBTASK] Operator console active — generation disabled. [%s] next, [%s] back, [%s] %s, [%s] freeze/unfreeze.\n%s",
            NEXT_KEY,
            BACK_KEY,
            HOME_KEY,
            _describe(self.home),
            FREEZE_KEY,
            steps,
        )
        names = self.shared_state.policy_names
        if len(names) > 1:
            logger.info(
                "[MODEL] %s. Freeze (f) first, then select; the swap takes effect on unfreeze.",
                ", ".join(f"[{k}] model {i}: {names[i]}" for k, i in MODEL_KEYS.items() if i < len(names)),
            )
        if self._hud_enabled:
            self._start_hud()

    def _start_hud(self) -> None:
        if self._live is not None:
            return
        from rich.console import Console
        from rich.live import Live

        console = self._hud_console if self._hud_console is not None else Console(stderr=True)
        renderable = _SubtaskHud(self.shared_state, self.home, action_queue=self.action_queue)
        redirect = self._hud_console is None
        live = Live(
            renderable,
            console=console,
            refresh_per_second=4,
            transient=False,
            redirect_stdout=redirect,
            redirect_stderr=redirect,
        )
        root_logger = logging.getLogger()
        swapped: list[tuple[logging.Logger, logging.Handler, logging.Handler]] = []
        for handler in list(root_logger.handlers):
            if type(handler) is logging.StreamHandler:
                replacement = _LiveConsoleHandler(live, console, handler)
                root_logger.removeHandler(handler)
                root_logger.addHandler(replacement)
                swapped.append((root_logger, handler, replacement))
        self._swapped_handlers = swapped
        self._live = live
        live.start(refresh=True)

    def _stop_hud(self) -> None:
        live = self._live
        self._live = None
        try:
            if live is not None:
                live.stop()
        finally:
            for target_logger, original, replacement in self._swapped_handlers:
                target_logger.removeHandler(replacement)
                target_logger.addHandler(original)
            self._swapped_handlers = []

    def _refresh_hud(self) -> None:
        live = self._live
        if live is not None:
            try:
                live.refresh()
            except Exception:
                logger.debug("HUD refresh failed", exc_info=True)

    def stop(self) -> None:
        try:
            if self.listener is not None:
                self.listener.stop()
                self.listener = None
        finally:
            self._stop_hud()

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
            self._refresh_hud()
        elif char == FREEZE_KEY:
            frozen = self.shared_state.toggle_freeze()
            logger.info("[FREEZE] %s", "freeze requested" if frozen else "unfreeze requested")
            self._refresh_hud()
        elif char in MODEL_KEYS:
            logger.info("[MODEL] %s", self.shared_state.select_policy(MODEL_KEYS[char]))
            self._refresh_hud()

    def _move(self, delta: int) -> None:
        cursor = self.shared_state.advance_subtask(delta)
        script = self.shared_state.subtask_script
        following = script[cursor + 1][0] if cursor + 1 < len(script) else "end of script"
        logger.info("[SUBTASK] [%d/%d] %s   (next: %s)", cursor + 1, len(script), _describe(script[cursor]), following)
        self._refresh_hud()


def _describe(entry: tuple) -> str:
    """Step text plus whatever metadata it latches, for the operator log."""
    meta = entry[2] if len(entry) > 2 else {}
    parts = []
    if "precision" in meta:
        parts.append(f"precision {meta['precision']}")
    if "contact" in meta:
        parts.append(f"contact: {phrase_for(meta['contact'])}")
    return f"{entry[0]} [{', '.join(parts)}]" if parts else entry[0]


def script_metadata(policy_cfg) -> tuple[list[dict], dict]:
    """Per-step and home prompt metadata from the policy config. Only channels whose
    list is set contribute a key (precision int, contact code); the config has
    already checked lengths and values."""
    script = getattr(policy_cfg, "eval_subtasks", None) or []
    precisions = getattr(policy_cfg, "eval_subtask_precisions", None)
    contacts = getattr(policy_cfg, "eval_subtask_contacts", None)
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
    return steps, home


def make_subtask_console(cfg, trainer, preprocessor, shared_state, action_queue=None) -> SubtaskConsole | None:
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
        action_queue=action_queue,
    )
