from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.rl.rtc_actor_runtime import (
    RTCSharedState,
    _current_leader_pose,
    _return_to_rest,
    _step_leader_shadow,
    encode_processed_anchor_leftover,
    rtc_inference_worker,
)


def test_handover_blend_reanchors_relative_joints_and_cosine_blends_all_dims() -> None:
    q = ActionQueue(RTCConfig(enabled=True))
    # Warm chunk inferred during intervention when arm was at [10, 20], gripper at -30.
    anchor_warm = torch.tensor([10.0, 20.0, -30.0])
    # Policy wanted +2 deg/tick on joint 0, 0 on joint 1, and gripper closing to -90.
    t_idx = torch.arange(10, dtype=torch.float32)
    proc = torch.stack(
        [
            10.0 + 2.0 * (t_idx + 1),
            torch.full((10,), 20.0),
            torch.full((10,), -90.0),
        ],
        dim=-1,
    )
    q.merge(
        original_actions=proc.clone(),
        processed_actions=proc.clone(),
        real_delay=0,
        anchor_state=anchor_warm,
        handover_ref_state=anchor_warm,
    )

    # Operator kept moving joint 0 to 25 (+15 deg) and joint 1 to 18 (-2 deg) before releasing;
    # gripper was held at -30 (abs_dims=(-1,) so gripper must NOT shift by state delta).
    state_rel = torch.tensor([25.0, 18.0, -30.0])
    from_action = torch.tensor([24.0, 18.0, -30.0])

    ok = q.handover_blend(
        from_action=from_action,
        current_state=state_rel,
        blend_steps=3,
        abs_dims=(-1,),
    )
    assert ok is True
    assert q.qsize() == 10
    assert q.handover_ref_state is None
    # Anchor state shifted on relative joints 0,1 (+15, -2), untouched on abs gripper (-30).
    assert torch.allclose(q.anchor_state, torch.tensor([25.0, 18.0, -30.0]))

    # Re-anchored unblended targets on ticks 0,1,2,3:
    # joint 0: (12, 14, 16, 18) + 15 = (27, 29, 31, 33)
    # joint 1: 20 - 2 = 18
    # gripper: -90 (unshifted by state delta, smoothly blended from -30 -> -90 over 3 steps)
    # Cosine weights for n=3: t=[1/3, 2/3, 1.0] -> w=[0.25, 0.75, 1.0]
    a0 = q.get()
    a1 = q.get()
    a2 = q.get()
    a3 = q.get()
    assert torch.allclose(a0, torch.tensor([0.75 * 24.0 + 0.25 * 27.0, 18.0, 0.75 * -30.0 + 0.25 * -90.0]), atol=1e-5)
    assert torch.allclose(a1, torch.tensor([0.25 * 24.0 + 0.75 * 29.0, 18.0, 0.25 * -30.0 + 0.75 * -90.0]), atol=1e-5)
    assert torch.allclose(a2, torch.tensor([31.0, 18.0, -90.0]), atol=1e-5)
    assert torch.allclose(a3, torch.tensor([33.0, 18.0, -90.0]), atol=1e-5)


def test_micro_intervention_slices_from_paused_index_and_blends() -> None:
    q = ActionQueue(RTCConfig(enabled=True))
    proc = torch.arange(20, dtype=torch.float32).unsqueeze(-1)  # [0, 1, ..., 19]
    q.merge(proc, proc, real_delay=0, anchor_state=torch.tensor([0.0]))
    # Autonomous rollout consumed 5 steps (0..4); robot enters intervention at state 5.0.
    for _ in range(5):
        q.get()
    q.set_handover_ref_state(torch.tensor([5.0]))

    # Operator nudges +4 deg to 9.0 and releases before any new chunk finishes.
    ok = q.handover_blend(
        from_action=torch.tensor([9.0]),
        current_state=torch.tensor([9.0]),
        blend_steps=3,
    )
    assert ok is True
    assert q.qsize() == 15  # steps 5..19 shifted by +4 -> [9, 10, 11, ...]
    assert q.get().item() == pytest.approx(0.75 * 9.0 + 0.25 * 9.0)
    assert q.get().item() == pytest.approx(0.25 * 9.0 + 0.75 * 10.0)
    assert q.get().item() == pytest.approx(11.0)


def test_handover_blend_keeps_flux3_processed_leftover_continuous() -> None:
    class _IdentityNorm:
        absolute_dims = [1]

        def _normalize_action(self, x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
            del inverse
            return x

    q = ActionQueue(RTCConfig(enabled=True))
    proc = torch.tensor([[11.0, -50.0], [12.0, -50.0], [13.0, -50.0], [14.0, -50.0]])
    q.merge(proc, proc, real_delay=0, anchor_state=torch.tensor([10.0, -20.0]), handover_ref_state=torch.tensor([10.0, -20.0]))
    q.handover_blend(from_action=torch.tensor([20.0, -20.0]), current_state=torch.tensor([20.0, -20.0]), blend_steps=2, abs_dims=(-1,))

    _, _, proc_left, _ = q.snapshot()
    encoded = encode_processed_anchor_leftover(proc_left, anchor_now=torch.tensor([20.0, -20.0]), chunk_size=4, normalizer=_IdentityNorm())
    # Relative joint 0 is smoothly positive delta from new anchor 20.0; abs joint 1 stays absolute.
    assert encoded[0, 0].item() == pytest.approx(0.5)
    assert encoded[1, 0].item() == pytest.approx(2.0)
    assert encoded[1, 1].item() == pytest.approx(-50.0)


def test_leader_shadow_catchup_respects_step_ceiling_without_extra_uart_poll() -> None:
    poll_calls = 0

    def _forbid_poll():
        nonlocal poll_calls
        poll_calls += 1
        return {"shoulder_pan.pos": 0.0, "gripper.pos": 0.0}

    teleop = SimpleNamespace(
        last_action={"shoulder_pan.pos": 0.0, "gripper.pos": -10.0},
        get_action=_forbid_poll,
    )
    pos = _current_leader_pose(teleop)
    assert poll_calls == 0
    assert pos == {"shoulder_pan.pos": 0.0, "gripper.pos": -10.0}

    target = {"shoulder_pan.pos": 3.5, "gripper.pos": -18.0}
    steps = []
    converged = False
    while not converged:
        pos, converged = _step_leader_shadow(pos, target, fps=30.0, deg_per_s=30.0)
        steps.append(dict(pos))

    # 3.5 deg at 1.0 deg/tick takes 4 ticks; gripper (-10 -> -18 = 8 deg at 3.0 deg/tick) takes 3 ticks.
    assert len(steps) == 4
    assert steps[0] == {"shoulder_pan.pos": 1.0, "gripper.pos": -13.0}
    assert steps[-1] == target


def test_return_to_rest_slews_pending_leader_offset_into_park_descent() -> None:
    sent: list[dict[str, float]] = []
    teleop = SimpleNamespace(
        send_feedback=lambda fb: sent.append(dict(fb)),
        disable_torque=lambda: None,
    )

    def _park(on_step=None):
        for p in (20.0, 19.5, 19.0):
            if on_step is not None:
                on_step({"shoulder_pan.pos": p})

    env = SimpleNamespace(send_actions_to_robot=True, robot=SimpleNamespace(park=_park))
    _return_to_rest(
        env,
        teleop,
        fps=30.0,
        leader_torqued=True,
        leader_shadow_pos={"shoulder_pan.pos": 0.0},
    )
    # Leader started 20 deg behind follower; each park tick advances by 1.0 deg instead of jumping 20 deg.
    assert [f["shoulder_pan.pos"] for f in sent] == [1.0, 2.0, 3.0]


def test_inference_worker_runs_unguided_during_intervention_and_replans_guided_on_release() -> None:
    rtc_cfg = RTCConfig(enabled=True, execution_horizon=4, blend_horizon=4, replan_steps=12)
    calls: list[dict] = []
    allow_midflight_finish = threading.Event()
    in_midflight = threading.Event()
    hold_next_call = threading.Event()

    class _Policy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                rtc_config=rtc_cfg,
                chunk_size=20,
                action_representation="anchor",
                action_encoding=None,
                delta_absolute_dims=(-1,),
                output_features={"action": SimpleNamespace(shape=(2,))},
            )

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch, inference_delay=0, prev_chunk_left_over=None, execution_horizon=None):
            if hold_next_call.is_set():
                hold_next_call.clear()
                in_midflight.set()
                allow_midflight_finish.wait(timeout=2.0)
            calls.append(
                {
                    "state": batch["observation.state"].clone(),
                    "has_prev": prev_chunk_left_over is not None,
                    "delay": inference_delay,
                    "horizon": execution_horizon,
                }
            )
            # Return normalized delta [+1, -40] across 20 steps; with identity postprocessor + anchor addition
            # we inspect the resulting queue directly.
            base = batch["observation.state"].reshape(1, 1, 2).expand(1, 20, 2).clone()
            base[..., 0] += 1.0
            base[..., 1] = -40.0
            return base

    class _NormStep:
        absolute_dims = [1]

        def _normalize_action(self, x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
            del inverse
            return x

    preprocessor = SimpleNamespace(steps=[_NormStep()])

    class _Trainer:
        def build_inference_batch(self, obs, task_str, cfg, **kwargs):
            del task_str, cfg, kwargs
            return {"observation.state": obs["observation.state"]}

    cfg = SimpleNamespace(
        env=SimpleNamespace(fps=30, features={"observation.state": SimpleNamespace(shape=(2,))}, features_map={}),
        policy=SimpleNamespace(
            task="test",
            input_features={"observation.state": SimpleNamespace(shape=(2,))},
            output_features={"action": SimpleNamespace(shape=(2,))},
            delta_absolute_dims=(-1,),
        ),
        inference_handover_blend_s=0.10,
    )

    shared = RTCSharedState()
    queue = ActionQueue(rtc_cfg)
    policy = _Policy()
    worker = threading.Thread(
        target=rtc_inference_worker,
        args=(policy, _Trainer(), preprocessor, None, shared, queue, None, torch.device("cpu"), cfg),
        daemon=True,
    )
    worker.start()
    try:
        assert shared.policy_ready_event.wait(timeout=2.0)
        calls.clear()  # ignore warmup calls

        # Start episode ALREADY intervening: worker must generate chunks continuously with has_prev=False.
        shared.update_observation({"observation.state": torch.tensor([10.0, -10.0])}, is_intervening=True)
        shared.set_episode_active(True)

        deadline = time.perf_counter() + 2.0
        while len(calls) < 2 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert len(calls) >= 2
        assert all(c["has_prev"] is False for c in calls)
        assert queue.qsize() == 20  # full unconsumed warm chunk waiting at index 0
        assert queue.handover_ref_state is not None

        # Pause the next in-flight unguided intervention call so we can simulate releasing mid-flight.
        hold_next_call.set()
        assert in_midflight.wait(timeout=2.0)

        # Operator releases at state [16.0, -10.0] with final hand command [16.0, -10.0].
        blended = queue.handover_blend(
            from_action=torch.tensor([16.0, -10.0]),
            current_state=torch.tensor([16.0, -10.0]),
            blend_steps=3,
            abs_dims=(-1,),
        )
        assert blended is True
        shared.update_observation({"observation.state": torch.tensor([16.0, -10.0])}, is_intervening=False)

        # Let the unguided mid-flight chunk finish: worker must drop it (qsize=20 > delay+horizon)
        # and immediately run a guided post-handover chunk (has_prev=True)!
        allow_midflight_finish.set()
        deadline = time.perf_counter() + 2.0
        while not any(c["has_prev"] is True for c in calls) and time.perf_counter() < deadline:
            time.sleep(0.01)

        assert any(c["has_prev"] is True for c in calls), "Expected immediate RTC-guided replan after handover"
    finally:
        shared.running = False
        allow_midflight_finish.set()
        worker.join(timeout=2.0)
