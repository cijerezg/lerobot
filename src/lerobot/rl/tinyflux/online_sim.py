"""In-process online MuJoCo environment and circular chunk-transition buffer for ``tinyflux_rl``.

Runs ``RebotB601Sim`` directly inside the training process: every trigger steps ``online_sim_chunks_per_trigger``
1-second chunks (30 physics ticks each) using the live policy, immediately commits exact chunk transitions whose
``s_{t + chunk}`` frame has been observed into ``OnlineTransitionBuffer``, and finalizes terminal chunks + ``return_to_go``
/ ``expert`` masks whenever a unit or episode ends.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as F_vision

from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.inference import state_window
from lerobot.rl.tinyflux import transitions
from lerobot.rl.tinyflux.rl_tinyflux import render_caption

FPS = 30
SLEW = [50.0] * 6 + [180.0]
CAMERAS = {"top": "ext", "wrist": "wrist"}
MAX_COMMAND_LAG_DEG = 10.0  # anti-windup clamp between integrated command anchor and measured joint position

# Column names shared with rl_tinyflux_trainer.py
STATE = "tinyflux_state"
NEXT_STATE = "tinyflux_next_state"
CHUNK = "tinyflux_chunk"
RETURN = "tinyflux_return"
BOOTSTRAP = "tinyflux_bootstrap"
VALID = "tinyflux_valid"
TO_GO = "tinyflux_return_to_go"
TERMS = "tinyflux_return_terms"
SIM = "tinyflux_sim"
EXPERT = "tinyflux_expert"


class OnlineTransitionBuffer:
    """Ring buffer of frame-level chunk transitions with zero image duplication and seam-safe lookback/lookahead."""

    def __init__(
        self,
        capacity: int,
        camera_keys: list[str],
        image_hw: tuple[int, int],
        obs_offsets: list[int],
        chunk_size: int,
        source_index: int,
        task_index: int,
    ) -> None:
        if capacity <= chunk_size + max(abs(o) for o in obs_offsets) + 2:
            raise ValueError(f"online_sim_buffer_capacity={capacity} is too small for chunk={chunk_size} and offsets={obs_offsets}")
        self.capacity = int(capacity)
        self.camera_keys = list(camera_keys)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.obs_offsets = [int(o) for o in obs_offsets]  # e.g. [-60, -30, 0]
        self.history_offsets = self.obs_offsets[:-1]  # e.g. [-60, -30]
        self.future_offsets = [o + chunk_size for o in self.obs_offsets if o + chunk_size > 0]  # e.g. [+30]
        self.chunk_size = int(chunk_size)
        self.max_back = max([0, *(-o for o in self.obs_offsets if o < 0)])
        self.max_forward = max([self.chunk_size, *self.future_offsets])
        self.source_index = int(source_index)
        self.task_index = int(task_index)

        h, w = self.image_hw
        n_obs = len(self.obs_offsets)
        self.images = {
            key: torch.empty((self.capacity, 3, h, w), dtype=torch.uint8) for key in self.camera_keys
        }
        self.ep_id = torch.full((self.capacity,), -1, dtype=torch.long)
        self.ep_step = torch.zeros((self.capacity,), dtype=torch.int32)
        self.ep_max_step = torch.zeros((self.capacity,), dtype=torch.int32)
        self.ready = torch.zeros((self.capacity,), dtype=torch.bool)

        self.state_win = torch.zeros((self.capacity, n_obs, 21), dtype=torch.float32)
        self.next_state_win = torch.zeros((self.capacity, n_obs, 21), dtype=torch.float32)
        self.chunk = torch.zeros((self.capacity, self.chunk_size, 7), dtype=torch.float32)
        self.chunk_return = torch.zeros((self.capacity,), dtype=torch.float32)
        self.bootstrap = torch.zeros((self.capacity,), dtype=torch.float32)
        self.valid = torch.zeros((self.capacity,), dtype=torch.bool)
        self.terms = torch.zeros((self.capacity,), dtype=torch.float32) if False else torch.zeros((self.capacity, 6), dtype=torch.float32)
        self.to_go = torch.zeros((self.capacity,), dtype=torch.float32)
        self.expert = torch.zeros((self.capacity,), dtype=torch.bool)

        self.write_pos = 0
        self.total_written = 0

    @property
    def num_ready(self) -> int:
        return int(self.ready.sum().item())

    def append_frame(self, ep_id: int, ep_step: int, camera_frames: dict[str, torch.Tensor]) -> int:
        """Write one rendered frame at ``write_pos``, invalidating any old transitions whose window touches ``write_pos``."""
        slot = self.write_pos
        # Old transitions behind `slot` that used `slot` as a future frame, or ahead of `slot` that used `slot` as history:
        if self.total_written >= self.capacity:
            if self.max_forward > 0:
                back_slots = (slot - torch.arange(0, self.max_forward + 1)) % self.capacity
                self.ready[back_slots] = False
            if self.max_back > 0:
                fwd_slots = (slot + torch.arange(1, self.max_back + 1)) % self.capacity
                self.ready[fwd_slots] = False
        else:
            self.ready[slot] = False

        for key in self.camera_keys:
            self.images[key][slot].copy_(camera_frames[key])
        self.ep_id[slot] = int(ep_id)
        self.ep_step[slot] = int(ep_step)
        self.ep_max_step[slot] = int(ep_step)
        self.write_pos = (slot + 1) % self.capacity
        self.total_written += 1
        return slot

    def commit_transitions(
        self,
        ep_id: int,
        slots: list[int],
        indices: np.ndarray,
        max_ep_step: int,
        *,
        state_win: np.ndarray,
        next_state_win: np.ndarray,
        chunk: np.ndarray,
        chunk_return: np.ndarray,
        bootstrap: np.ndarray,
        valid: np.ndarray,
        terms: np.ndarray,
        to_go: np.ndarray,
        expert: np.ndarray,
    ) -> int:
        """Commit transition metadata for ``indices`` (0-based within episode) whose slots have not been overwritten."""
        if len(indices) == 0:
            return 0
        slot_tensor = torch.tensor([slots[int(i)] for i in indices], dtype=torch.long)
        intact = self.ep_id[slot_tensor] == int(ep_id)
        # Also verify the oldest lookback slot (frame 0 of the episode) is still intact if needed:
        first_slot = slots[0]
        if int(self.ep_id[first_slot].item()) != int(ep_id):
            return 0
        if not bool(intact.all()):
            keep = intact.numpy()
            indices = indices[keep]
            slot_tensor = slot_tensor[intact]
        if len(indices) == 0:
            return 0

        self.state_win[slot_tensor] = torch.as_tensor(state_win[indices], dtype=torch.float32)
        self.next_state_win[slot_tensor] = torch.as_tensor(next_state_win[indices], dtype=torch.float32)
        self.chunk[slot_tensor] = torch.as_tensor(chunk[indices], dtype=torch.float32)
        self.chunk_return[slot_tensor] = torch.as_tensor(chunk_return[indices], dtype=torch.float32)
        self.bootstrap[slot_tensor] = torch.as_tensor(bootstrap[indices], dtype=torch.float32)
        self.valid[slot_tensor] = torch.as_tensor(valid[indices], dtype=torch.bool)
        self.terms[slot_tensor] = torch.as_tensor(terms[indices], dtype=torch.float32)
        self.to_go[slot_tensor] = torch.as_tensor(to_go[indices], dtype=torch.float32)
        self.expert[slot_tensor] = torch.as_tensor(expert[indices], dtype=torch.bool)

        # Update ep_max_step on all intact slots of this episode so future clamping knows the latest frame:
        all_slots = torch.tensor(slots[: max_ep_step + 1], dtype=torch.long)
        still_same = self.ep_id[all_slots] == int(ep_id)
        self.ep_max_step[all_slots[still_same]] = int(max_ep_step)

        self.ready[slot_tensor] = self.valid[slot_tensor]
        return int(self.ready[slot_tensor].sum().item())

    def backfill_episode(
        self,
        ep_id: int,
        slots: list[int],
        to_go: np.ndarray,
        expert: np.ndarray,
    ) -> None:
        """Update ``to_go`` and ``expert`` across all intact slots of a completed episode."""
        if not slots:
            return
        slot_tensor = torch.tensor(slots, dtype=torch.long)
        intact = self.ep_id[slot_tensor] == int(ep_id)
        if not bool(intact.any()):
            return
        idx_np = np.flatnonzero(intact.numpy())
        valid_slots = slot_tensor[intact]
        self.to_go[valid_slots] = torch.as_tensor(to_go[idx_np], dtype=torch.float32)
        self.expert[valid_slots] = torch.as_tensor(expert[idx_np], dtype=torch.bool)

    def sample(self, batch_size: int, device: torch.device | str, generator: torch.Generator | None = None) -> dict[str, Any]:
        """Draw ``batch_size`` ready transitions in the exact ``raw`` dict layout ``TinyFluxTrainer`` consumes."""
        ready_slots = torch.nonzero(self.ready, as_tuple=False).reshape(-1)
        if len(ready_slots) == 0:
            raise RuntimeError("OnlineTransitionBuffer has no ready transitions to sample.")
        picks = torch.randint(0, len(ready_slots), (batch_size,), generator=generator)
        slots = ready_slots[picks]  # CPU long (B,)
        steps = self.ep_step[slots].long()
        max_steps = self.ep_max_step[slots].long()

        state: dict[str, torch.Tensor] = {}
        info: dict[str, torch.Tensor] = {}
        for key in self.camera_keys:
            img_buf = self.images[key]
            state[key] = img_buf[slots].to(device)
            if self.history_offsets:
                hist_slots = []
                for off in self.history_offsets:  # e.g. -60, -30
                    target_step = (steps + off).clamp(min=0)
                    delta = target_step - steps
                    hist_slots.append((slots + delta) % self.capacity)
                hist_idx = torch.stack(hist_slots, dim=1)  # (B, n_hist)
                state[f"history.{key}"] = img_buf[hist_idx].to(device)
            if self.future_offsets:
                fut_slots = []
                for off in self.future_offsets:  # e.g. +30
                    target_step = torch.minimum(steps + off, max_steps)
                    delta = target_step - steps
                    fut_slots.append((slots + delta) % self.capacity)
                fut_idx = torch.stack(fut_slots, dim=1)  # (B, n_fut)
                info[f"future.{key}"] = img_buf[fut_idx].to(device)

        info[STATE] = self.state_win[slots].to(device)
        info[NEXT_STATE] = self.next_state_win[slots].to(device)
        info[CHUNK] = self.chunk[slots].to(device)
        info[RETURN] = self.chunk_return[slots].to(device)
        info[BOOTSTRAP] = self.bootstrap[slots].to(device)
        info[VALID] = self.valid[slots].to(device)
        info[TERMS] = self.terms[slots].to(device)
        info[TO_GO] = self.to_go[slots].to(device)
        info[SIM] = torch.ones((batch_size,), dtype=torch.bool, device=device)
        info[EXPERT] = self.expert[slots].to(device)
        info["source_index"] = torch.full((batch_size,), self.source_index, dtype=torch.long, device=device)
        info["task_index"] = torch.full((batch_size,), self.task_index, dtype=torch.long, device=device)

        return {
            "state": state,
            "next_state": {},
            "action": torch.zeros((batch_size, 7), device=device),
            "reward": info[RETURN],
            "done": (info[BOOTSTRAP] == 0).float(),
            "truncated": torch.zeros((batch_size,), device=device),
            "complementary_info": info,
        }


def anti_windup_anchor(last_command: np.ndarray, pos: np.ndarray, max_lag_deg: float = MAX_COMMAND_LAG_DEG) -> np.ndarray:
    """Clamp ``last_command[:6]`` within ``+-max_lag_deg`` of measured ``pos[:6]`` so blocked joints never wind up."""
    anchor = last_command.copy()
    anchor[:6] = np.clip(anchor[:6], pos[:6] - max_lag_deg, pos[:6] + max_lag_deg)
    return anchor


class OnlineSimRunner:
    """Persistent in-process MuJoCo small-objects environment stepped chunk-by-chunk during RL training."""

    def __init__(
        self,
        policy_cfg,
        output_dir: str | Path | None,
        source_index: int,
        task_index: int,
        seed: int = 0,
    ) -> None:
        from lerobot.robots.rebot_b601_sim import rewards as RW
        from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig
        from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim
        from lerobot.robots.rebot_b601_sim.tasks import task_for

        self._RW = RW
        self._MujocoCameraConfig = MujocoCameraConfig
        self._RebotB601SimRobotConfig = RebotB601SimRobotConfig
        self._RebotB601Sim = RebotB601Sim
        self._task_spec = task_for("die_cup_left_p1")
        self.task_str = self._task_spec.task
        self.captions = [render_caption(self.task_str)]

        self.policy_cfg = policy_cfg
        self.output_dir = Path(output_dir) / "online_sim" if output_dir else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(seed)
        self.sample_rng = torch.Generator(device="cpu")
        self.sample_rng.manual_seed(seed + 101)

        self.buffer = OnlineTransitionBuffer(
            capacity=policy_cfg.online_sim_buffer_capacity,
            camera_keys=policy_cfg.camera_keys,
            image_hw=policy_cfg.image_storage_size,
            obs_offsets=policy_cfg.obs_offsets,
            chunk_size=policy_cfg.model.chunk_size,
            source_index=source_index,
            task_index=task_index,
        )

        self.scene_folders: list[Path] = []
        if policy_cfg.online_sim_scenes_dir is not None:
            scenes_root = Path(policy_cfg.online_sim_scenes_dir)
            if scenes_root.exists():
                self.scene_folders = sorted(scenes_root.glob("ep_*"))
        self._scene_order: list[int] = []
        self._drawn_scene_setup = None
        self._generated_scene_idx = 0

        # Active episode state
        self.robot = None
        self.reward = None
        self.joint_low = None
        self.joint_high = None
        self.current_scene: Path | None = None
        self.ep_id = -1
        self.t = 0
        self.unit_start = 0
        self.seen_placed: set[str] = set()
        self.committed_up_to = 0
        self.snapshots: deque[torch.Tensor] = deque(maxlen=len(policy_cfg.obs_offsets))
        self.ep_slots: list[int] = []
        self.ep_states: list[np.ndarray] = []
        self.ep_vels: list[np.ndarray] = []
        self.ep_efforts: list[np.ndarray] = []
        self.ep_actions: list[np.ndarray] = []
        self.ep_terms: list[list[float]] = []

        # Aggregate telemetry
        self.episodes_finished = 0
        self.total_chunks = 0
        self.recent_returns: deque[float] = deque(maxlen=20)
        self.recent_placed_frac: deque[float] = deque(maxlen=20)
        self.recent_unit_success: deque[float] = deque(maxlen=20)
        atexit.register(self.close_robot)

    def _next_scene_folder(self) -> Path:
        if self.scene_folders:
            if not self._scene_order:
                self._scene_order = self.rng.permutation(len(self.scene_folders)).tolist()
            return self.scene_folders[self._scene_order.pop()]
        # Fallback: sample fresh scene on disk via make_rl_episodes
        sim_builders = Path(__file__).resolve().parents[4] / "scripts" / "sim_builders" / "small_objects"
        if str(sim_builders) not in sys.path:
            sys.path.insert(0, str(sim_builders))
        import make_rl_episodes as M  # noqa: PLC0415

        gen_root = (self.output_dir or Path("outputs/online_sim_scenes")).resolve() / "rebot_b601_sim" / "scenes"
        if self._drawn_scene_setup is None:
            self._drawn_scene_setup = M.setup(gen_root)
        folder = gen_root / f"ep_{self._generated_scene_idx:05d}"
        self._generated_scene_idx += 1
        if not folder.exists():
            M.episode(folder, np.random.default_rng(int(self.rng.integers(0, 2**31 - 1))), self._drawn_scene_setup)
        return folder

    def _start_episode(self) -> None:
        self.close_robot()
        folder = self._next_scene_folder()
        self.current_scene = folder
        cfg = self._RebotB601SimRobotConfig(
            scene=str(folder / "scene.xml"),
            pos_vel_velocity=SLEW,
            **dict(self._task_spec.robot),
            cameras={
                k: self._MujocoCameraConfig(camera=cam, height=480, width=640, fps=FPS)
                for k, cam in CAMERAS.items()
            },
        )
        self.robot = self._RebotB601Sim(cfg)
        self.robot.connect()
        self.reward = self._RW.StepReward(self.robot.model, self.robot.data, FPS)
        self.joint_low, self.joint_high = np.array(list(self.robot.config.joint_limits.values())).T
        self.ep_id += 1
        self.t = 0
        self.unit_start = 0
        self.seen_placed = set()
        self.committed_up_to = 0
        self.snapshots.clear()
        self.ep_slots = []
        self.ep_states = []
        self.ep_vels = []
        self.ep_efforts = []
        self.ep_actions = []
        self.ep_terms = []

    def close_robot(self) -> None:
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception:
                pass
            self.robot = None

    def _compute_episode_columns(self, episode_ended: bool, ended_by_limit: bool) -> dict[str, np.ndarray]:
        n = len(self.ep_actions)
        frames = pd.DataFrame({"episode_index": np.zeros(n, dtype=np.int64), "action": list(self.ep_actions),
                               "observation.state": list(self.ep_states), "observation.velocity": list(self.ep_vels),
                               "observation.effort": list(self.ep_efforts)})
        states = windows.states(frames)
        commands = np.stack(self.ep_actions).astype(np.float32)
        actions = windows.command_targets(commands, frames, self.policy_cfg.delta_absolute_dims)
        actions[0, :6] = commands[0, :6] - states[0, :6]

        placed, released = self._RW.unit_events(self.reward.rows)
        failed = np.zeros(n, dtype=bool)
        if episode_ended and ended_by_limit and n > 0:
            failed[-1] = True
        unit_frames = round(self.policy_cfg.unit_max_s * FPS)
        done, failure, _ = transitions.units(
            placed, released, failed, np.zeros(n, dtype=np.int64), unit_frames, apply_timeout=True
        )
        weights = self.policy_cfg.reward_weights
        raw_terms = np.asarray(self.ep_terms, dtype=np.float64)  # (n, 5): progress, time, torque, table, drop
        all_raw = np.column_stack([raw_terms, failure])
        w_vec = np.array([weights[k] for k in transitions.REWARD_TERMS], dtype=np.float64)
        terms = all_raw * w_vec[None, :]

        chunk = self.policy_cfg.model.chunk_size
        offsets = np.asarray(self.policy_cfg.obs_offsets)
        cols = transitions.chunk_transitions(terms, done, frames, chunk, self.policy_cfg.discount)
        to_go = transitions.returns_to_go(terms.sum(axis=1), done, frames, self.policy_cfg.discount).astype(np.float32)
        expert = transitions.unit_succeeded(done, failure < 0, frames, truncated_ok=False)
        return {
            "state_win": windows.windows(states, frames, offsets),
            "next_state_win": windows.windows(states, frames, offsets + chunk),
            "chunk": windows.windows(actions, frames, range(chunk)),
            "return": cols["return"],
            "bootstrap": cols["bootstrap"],
            "valid": cols["valid"],
            "terms": cols["terms"],
            "to_go": to_go,
            "expert": expert,
            "done": done,
            "placed": placed,
            "released": released,
            "failure": failure,
        }

    @torch.no_grad()
    def step_chunks(self, policy, num_chunks: int | None = None) -> dict[str, float]:
        """Execute ``num_chunks`` 1-second chunks in MuJoCo and push ready transitions into ``self.buffer``."""
        t0 = time.perf_counter()
        policy = getattr(policy, "module", policy)
        was_training = policy.training
        policy.eval()
        device = next(policy.model.parameters()).device
        c = self.policy_cfg
        chunk_len = c.model.chunk_size
        n_chunks = num_chunks if num_chunks is not None else max(1, int(c.online_sim_chunks_per_trigger))
        hw = list(c.image_storage_size)

        try:
            for _ in range(n_chunks):
                if self.robot is None:
                    self._start_episode()

                # Observe at chunk decision boundary and predict a 30-step chunk (with exploration noise)
                obs = self.robot.get_observation()
                pos, vel, torque = (
                    np.array([obs[f"{name}.{k}"] for name in self.robot.motor_names], dtype=np.float32)
                    for k in ("pos", "vel", "torque")
                )
                cam_resized = {
                    key: F_vision.resize(torch.as_tensor(obs[key.split(".")[-1]]).permute(2, 0, 1), hw)
                    for key in c.camera_keys
                }
                cams_gpu = torch.stack([cam_resized[key] for key in c.camera_keys])[None].to(device).float() / 255.0
                latent = policy.encode(cams_gpu)
                for _ in range(1 if self.snapshots else len(c.obs_offsets)):
                    self.snapshots.append(latent)

                all_pos = np.array(self.ep_states + [pos])
                idx_win = np.clip(len(all_pos) - 1 + np.asarray(c.obs_offsets), 0, None)
                st_win = state_window(all_pos[idx_win], self.ep_vels + [vel], self.ep_efforts + [torque], c.obs_offsets)
                obs_tokens = policy.model.observe(
                    *policy.inputs(self.captions, list(self.snapshots), torch.as_tensor(st_win)[None].to(device))
                )
                raw_mean, log_std = policy.model.act(obs_tokens)
                act_scaled, _ = policy.model.actor.sample(raw_mean, log_std)
                act_deg = policy.scale(act_scaled[0].double(), "action", inverse=True).cpu().numpy()

                anchor = anti_windup_anchor(self.ep_actions[-1], pos) if self.t > 0 else pos
                commands = np.concatenate([anchor[:6] + act_deg[:, :6].cumsum(0), act_deg[:, 6:]], axis=1)
                commands = np.clip(commands, self.joint_low, self.joint_high).astype(np.float32)

                episode_ended = False
                ended_by_limit = False
                for k in range(chunk_len):
                    if k > 0:
                        obs = self.robot.get_observation()
                        pos, vel, torque = (
                            np.array([obs[f"{name}.{m}"] for name in self.robot.motor_names], dtype=np.float32)
                            for m in ("pos", "vel", "torque")
                        )
                        cam_resized = {
                            key: F_vision.resize(torch.as_tensor(obs[key.split(".")[-1]]).permute(2, 0, 1), hw)
                            for key in c.camera_keys
                        }

                    slot = self.buffer.append_frame(self.ep_id, self.t, cam_resized)
                    self.ep_slots.append(slot)
                    cmd = commands[k]
                    self.robot.send_action(
                        {f"{name}.pos": float(v) for name, v in zip(self.robot.motor_names, cmd, strict=True)}
                    )
                    row = self.reward.step()
                    self.ep_states.append(pos)
                    self.ep_vels.append(vel)
                    self.ep_efforts.append(torque)
                    self.ep_actions.append(cmd)
                    self.ep_terms.append([float(row[term]) for term in self._RW.TERMS])
                    self.t += 1

                    placed_now = {name for name, o in row["objects"].items() if o["placed"]}
                    if (placed_now - self.seen_placed) or row["drop"] < 0:
                        self.unit_start = self.t
                    self.seen_placed |= placed_now

                    if row["done"]:
                        episode_ended = True
                        break
                    if self.t - self.unit_start >= round(c.unit_max_s * FPS):
                        episode_ended = True
                        ended_by_limit = True
                        break

                self.total_chunks += 1
                n = len(self.ep_actions)
                # Frames [committed_up_to .. ready_end) now have their exact s_{t + chunk} observed:
                ready_end = n if episode_ended else max(0, n - chunk_len)
                if ready_end > self.committed_up_to:
                    cols = self._compute_episode_columns(episode_ended=episode_ended, ended_by_limit=ended_by_limit)
                    new_indices = np.arange(self.committed_up_to, ready_end, dtype=np.int64)
                    self.buffer.commit_transitions(
                        ep_id=self.ep_id,
                        slots=self.ep_slots,
                        indices=new_indices,
                        max_ep_step=n - 1,
                        state_win=cols["state_win"],
                        next_state_win=cols["next_state_win"],
                        chunk=cols["chunk"],
                        chunk_return=cols["return"],
                        bootstrap=cols["bootstrap"],
                        valid=cols["valid"],
                        terms=cols["terms"],
                        to_go=cols["to_go"],
                        expert=cols["expert"],
                    )
                    self.committed_up_to = ready_end
                    if episode_ended:
                        self.buffer.backfill_episode(self.ep_id, self.ep_slots, cols["to_go"], cols["expert"])
                        self._finish_episode(row, cols, ended_by_limit)
        finally:
            if was_training:
                policy.train()

        return self.metrics(sim_seconds=time.perf_counter() - t0)

    def _finish_episode(self, last_row: dict, cols: dict[str, np.ndarray], ended_by_limit: bool) -> None:
        self.episodes_finished += 1
        n_objects = max(1, len(last_row["objects"]))
        n_placed = sum(1 for o in last_row["objects"].values() if o["placed"])
        done = cols["done"]
        placed = cols["placed"]
        units_total = max(1, int(done.sum()))
        units_ok = int((done & placed).sum())
        starts = np.append(0, np.flatnonzero(done)[:-1] + 1) if done.any() else np.array([0])
        ret_per_unit = float(cols["to_go"][starts].mean())
        ended = "placed" if last_row["success"] else "off_desk" if last_row["done"] else "time_limit"

        self.recent_returns.append(ret_per_unit)
        self.recent_placed_frac.append(n_placed / n_objects)
        self.recent_unit_success.append(units_ok / units_total)

        scene_name = self.current_scene.name if self.current_scene is not None else f"ep_{self.ep_id}"
        logging.info(
            f"[TINYFLUX] online_sim ep {self.episodes_finished} ({scene_name}): ended={ended} "
            f"placed={n_placed}/{n_objects} units_ok={units_ok}/{units_total} "
            f"ret/unit={ret_per_unit:.3f} ticks={self.t} buffer_ready={self.buffer.num_ready}"
        )
        save_every = int(self.policy_cfg.online_sim_save_every_episodes)
        if self.output_dir is not None and save_every > 0 and self.episodes_finished % save_every == 0:
            summary = {
                "online_episode": self.episodes_finished,
                "scene": scene_name,
                "ended": ended,
                "ticks": self.t,
                "seconds": round(self.t / FPS, 2),
                "objects": n_objects,
                "placed": n_placed,
                "units_total": units_total,
                "units_placed": units_ok,
                "return_per_unit": round(ret_per_unit, 4),
            }
            (self.output_dir / f"ep_{self.episodes_finished:05d}_summary.json").write_text(
                json.dumps(summary, indent=1) + "\n"
            )
        self.close_robot()

    def metrics(self, sim_seconds: float = 0.0) -> dict[str, float]:
        out: dict[str, float] = {
            "online/buffer_ready": float(self.buffer.num_ready),
            "online/chunks": float(self.total_chunks),
            "online/episodes": float(self.episodes_finished),
            "run/sim_seconds": sim_seconds,
        }
        if self.recent_returns:
            out["online/return_per_unit"] = float(np.mean(self.recent_returns))
            out["online/placed_frac"] = float(np.mean(self.recent_placed_frac))
            out["online/unit_success"] = float(np.mean(self.recent_unit_success))
        return out
