"""Analytic checks for inverse direction, discrete refinement and forward restarts."""
from types import SimpleNamespace

import pytest
import torch

from lerobot.probes.flow_roundtrip import (
    experiment_grid, forward_path, inverse_path, reconstruction_metrics,
)


def test_constant_field_roundtrips_from_every_time():
    target = torch.tensor([[[2.0, -3.0]]])
    velocity = lambda x, t: torch.ones_like(x) * 2
    inverse = inverse_path(target, velocity, 20)
    torch.testing.assert_close(inverse[0], target - 2)
    for k in (0, 5, 10, 15, 20):
        path = forward_path(inverse[k], velocity, 20, k)
        assert len(path) == 21 - k
        torch.testing.assert_close(path[-1], target)
        torch.testing.assert_close(path, inverse[k:])


def test_refinement_inverts_discrete_map_not_naive_reverse_ode():
    target = torch.tensor([[[2.0]]])
    velocity = lambda x, t: 2 * x + t
    naive = inverse_path(target, velocity, 10)
    refined = inverse_path(target, velocity, 10, refine=12)
    assert abs((forward_path(naive[0], velocity, 10)[-1] - target).item()) > .1
    torch.testing.assert_close(forward_path(refined[0], velocity, 10)[-1], target, atol=2e-6, rtol=0)
    # Analytic discrete inverse of y_next = 1.2*y + (k/10)/10.
    x = target.clone()
    for k in reversed(range(10)):
        x = (x - (k / 10) / 10) / 1.2
    torch.testing.assert_close(refined[0], x)


def test_forward_native_dtype_matches_deployed_euler_arithmetic():
    start = torch.tensor([[[.3, -.7]]], dtype=torch.bfloat16)
    velocity = lambda x, t: x * .4 + torch.tensor(t, dtype=x.dtype)
    actual = forward_path(start, velocity, 20)
    expected = start.clone()
    for k in range(20):
        expected = expected + (1.0 / 20) * velocity(expected, k / 20)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual[-1], expected)
    fp32 = forward_path(start.float(), velocity, 20)
    assert not torch.equal(actual[-1].float(), fp32[-1])


def test_metrics_ignore_padded_joints_and_reject_nonfinite_valid_values():
    target = torch.zeros(1, 2, 3)
    recon = torch.tensor([[[3., 4., float('nan')], [3., 4., 1000.]]])
    valid = torch.tensor([True, True, False])
    metrics = reconstruction_metrics(recon, target, valid)
    assert metrics == pytest.approx({'mse': 12.5, 'rms': (12.5)**.5, 'mae': 3.5, 'max_abs': 4.})
    recon[0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='non-finite'):
        reconstruction_metrics(recon, target, valid)


@pytest.mark.parametrize('steps,times', [('0', '0,1'), ('10', '0,0.25'), ('20', '-1,0'), ('20', '0.5,1')])
def test_invalid_experiment_grid_is_rejected(steps, times):
    with pytest.raises(ValueError):
        experiment_grid(SimpleNamespace(inv_roundtrip_steps=steps, inv_roundtrip_refinements='0,4', inv_roundtrip_times=times))


def test_capture_and_report_preserve_paths_and_production_check(tmp_path, monkeypatch):
    import json
    from contextlib import contextmanager

    import numpy as np

    from lerobot.probes import utils
    from lerobot.probes.flow_roundtrip import run_experiment

    monkeypatch.setattr(utils, 'probe_image_stride', lambda cfg: 1)
    monkeypatch.setattr(utils, 'sample_episodes_evenly', lambda *args: [(3, 6, 9)])
    monkeypatch.setattr(utils, 'probe_frame_inputs', lambda *args, **kwargs: {})
    calls = []

    @contextmanager
    def prepare(adapter, frame):
        target = torch.tensor([[[2., -3., 0.]]])
        valid = torch.tensor([True, True, False])

        def velocity(x, t, native=False):
            return torch.tensor([[[.5, .5, 0.]]], dtype=x.dtype)

        def deployed(noise, n):
            calls.append(n)
            return forward_path(noise, velocity, n)[-1]

        yield target, valid, velocity, torch.float32, deployed

    own = SimpleNamespace(inv_roundtrip_steps='4', inv_roundtrip_refinements='0,4',
                          inv_roundtrip_times='0,0.5,1', inv_out=str(tmp_path),
                          inv_val_frames_per_episode=1, inv_val_max_episodes=1, inv_seed=42)
    adapter = SimpleNamespace(chunk_size=1, _policy=SimpleNamespace(
        _rtc_enabled=lambda: False, config=SimpleNamespace(mask_action_dim_padding=True)))
    run_experiment(adapter, None, None, own, prepare, {'checkpoint': 'analytic-test'})
    assert len(calls) == 4  # both target types and refinement settings
    data = json.loads((tmp_path / 'roundtrip.json').read_text())
    assert len(data['records']) == 12
    assert max(r['rms'] for r in data['records']) < 1e-6
    assert (tmp_path / 'roundtrip.html').is_file()
    assert (tmp_path / 'roundtrip.png').is_file()
    with np.load(tmp_path / 'trajectories_0000.npz') as arrays:
        assert arrays['demo_n4_r0_inverse'].shape == (5, 1, 1, 3)
        assert arrays['demo_n4_r0_forward_k2'].shape == (3, 1, 1, 3)


def test_mse_summary_averages_squared_errors_not_rms():
    from lerobot.probes.flow_roundtrip_report import mse_summary

    result = mse_summary([{'rms': 1.}, {'rms': 3.}])
    assert result['mean_mse'] == 5.  # mean([1**2, 3**2]), not mean([1, 3])**2 = 4
    result = mse_summary([{'rms': 1., 'mse': 2.}, {'rms': 3., 'mse': 8.}])
    assert result['mean_mse'] == 5.  # explicitly recorded MSE takes precedence
