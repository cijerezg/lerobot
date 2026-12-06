"""Statistical estimators for multi-seed MuJoCo sim evaluation and post-hoc scene comparisons.

Provides:
- Per-scene sample statistics (mean, sample SD, SE, exact Student-t 95% CI, min/max).
- Pooled within-scene standard error across scenes in a tier or benchmark suite.
- Post-hoc scene-by-scene two-checkpoint / two-experiment hypothesis tests:
  - Welch's two-sample t-test with Welch-Satterthwaite degrees of freedom.
  - Empirical-Bayes moderated Welch t-test (shrinking noisy small-K variance toward the tier's
    median within-scene variance to prevent false positives when K seeds accidentally coincide).
  - Exact two-sample permutation test (enumerating all (n_A + n_B choose n_A) splits up to 8 vs 8 = 12,870,
    with deterministic Monte Carlo fallback for larger K) and Mann-Whitney pairwise win probability.
  - Two-sided Fisher's exact test on discrete stage hit counts (contact, proper lift, placement).
  - Benjamini-Hochberg false discovery rate (FDR q-values) across scenes.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
import math

import numpy as np
from scipy import stats


def scene_sample_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    """Compute sample summary statistics for ``K`` seed rollouts of a single scene."""
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "se": None, "ci95": None, "min": None, "max": None}
    mean = float(np.mean(arr))
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if n < 2:
        return {
            "n": n,
            "mean": round(mean, 4),
            "sd": None,
            "se": None,
            "ci95": None,
            "min": round(vmin, 4),
            "max": round(vmax, 4),
        }
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "se": round(se, 4),
        "ci95": round(t_crit * se, 4),
        "min": round(vmin, 4),
        "max": round(vmax, 4),
    }


def pooled_mean_se(scene_ses: Sequence[float | None], n_total_scenes: int | None = None) -> float | None:
    """Standard error of an unweighted average across ``L`` independent scenes: ``sqrt(sum(se_l^2)) / L``."""
    valid = [float(s) for s in scene_ses if s is not None and math.isfinite(float(s))]
    if not valid:
        return None
    denom = n_total_scenes if (n_total_scenes is not None and n_total_scenes >= len(valid)) else len(valid)
    if len(valid) < denom:
        # Scale variance proportionally if a subset of scenes had <2 episodes
        mean_var = sum(s * s for s in valid) / len(valid)
        return round(math.sqrt(mean_var / denom), 4)
    return round(math.sqrt(sum(s * s for s in valid)) / denom, 4)


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """Step-up Benjamini-Hochberg FDR q-values, preserving ``None`` entries in place."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda pair: pair[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_minus_1 in range(m - 1, -1, -1):
        _, p_val = indexed[rank_minus_1]
        rank = rank_minus_1 + 1
        running_min = min(running_min, p_val * m / rank)
        q_sorted[rank_minus_1] = min(1.0, running_min)
    for (orig_idx, _), q_val in zip(indexed, q_sorted, strict=True):
        out[orig_idx] = round(q_val, 6)
    return out


def _welch_t(
    mean_a: float,
    var_a: float,
    n_a: int,
    df_a: float,
    mean_b: float,
    var_b: float,
    n_b: int,
    df_b: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(se_delta, t_stat, df_welch, p_two_sided)`` for two independent Gaussian samples."""
    delta = mean_b - mean_a
    term_a = var_a / n_a
    term_b = var_b / n_b
    se_sq = term_a + term_b
    se = math.sqrt(max(0.0, se_sq))
    if se <= 1e-15:
        if abs(delta) <= 1e-15:
            return 0.0, 0.0, float(df_a + df_b), 1.0
        return 0.0, math.copysign(math.inf, delta), None, None
    denom = 0.0
    if df_a > 0 and term_a > 0:
        denom += (term_a * term_a) / df_a
    if df_b > 0 and term_b > 0:
        denom += (term_b * term_b) / df_b
    if denom <= 0:
        return se, None, None, None
    df = (se_sq * se_sq) / denom
    t_val = delta / se
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=df))
    return se, t_val, df, p_val


def _two_sample_permutation_p(
    a: np.ndarray,
    b: np.ndarray,
    *,
    max_exact_splits: int = 20000,
    n_mc: int = 20000,
    seed: int = 0,
) -> float | None:
    """Exact two-sided mean-difference permutation p-value (Monte Carlo when n_splits > max_exact_splits)."""
    n_a, n_b = int(a.size), int(b.size)
    if n_a < 1 or n_b < 1:
        return None
    pooled = np.concatenate([a, b])
    n_tot = n_a + n_b
    total_sum = float(np.sum(pooled))
    obs_diff = abs(float(np.mean(b) - np.mean(a)))
    if obs_diff <= 1e-15:
        return 1.0

    n_splits = math.comb(n_tot, n_a)
    inv_a = 1.0 / n_a
    inv_b = 1.0 / n_b
    tol = obs_diff - 1e-12

    if n_splits <= max_exact_splits:
        idx = np.fromiter(
            (i for comb in combinations(range(n_tot), n_a) for i in comb),
            dtype=np.intp,
            count=n_splits * n_a,
        ).reshape(n_splits, n_a)
        sums_a = pooled[idx].sum(axis=1)
        diffs = np.abs((total_sum - sums_a) * inv_b - sums_a * inv_a)
        extreme = int(np.count_nonzero(diffs >= tol))
        return float(extreme / n_splits)

    rng = np.random.default_rng(seed)
    extreme = 1  # Phipson & Smyth (+1/+1) exact Monte Carlo p-value
    chunk = 2000
    done = 0
    while done < n_mc:
        m = min(chunk, n_mc - done)
        perms = np.argsort(rng.random((m, n_tot)), axis=1)[:, :n_a]
        sums_a = pooled[perms].sum(axis=1)
        diffs = np.abs((total_sum - sums_a) * inv_b - sums_a * inv_a)
        extreme += int(np.count_nonzero(diffs >= tol))
        done += m
    return float(extreme / (n_mc + 1))


def compare_two_samples(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    prior_var: float | None = None,
    prior_df: float = 1.0,
    max_exact_splits: int = 20000,
    seed: int = 0,
) -> dict:
    """Compare ``values_b`` (candidate) against ``values_a`` (baseline) on a single scene."""
    a = np.asarray([float(v) for v in values_a if v is not None and math.isfinite(float(v))], dtype=np.float64)
    b = np.asarray([float(v) for v in values_b if v is not None and math.isfinite(float(v))], dtype=np.float64)
    stats_a = scene_sample_stats(a)
    stats_b = scene_sample_stats(b)
    n_a, n_b = int(a.size), int(b.size)
    if n_a == 0 or n_b == 0:
        return {
            "a": stats_a,
            "b": stats_b,
            "delta": None,
            "se_delta": None,
            "t_welch": None,
            "df_welch": None,
            "p_welch": None,
            "t_mod": None,
            "p_mod": None,
            "p_perm": None,
            "wins": None,
            "ties": None,
            "losses": None,
            "win_prob": None,
        }

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    delta = mean_b - mean_a

    # Pairwise seed comparisons (Mann-Whitney U decomposition over all n_a * n_b pairs)
    diff_mat = b[:, None] - a[None, :]
    wins = int(np.count_nonzero(diff_mat > 1e-12))
    losses = int(np.count_nonzero(diff_mat < -1e-12))
    ties = int(n_a * n_b - wins - losses)
    win_prob = (wins + 0.5 * ties) / (n_a * n_b)

    p_perm = _two_sample_permutation_p(a, b, max_exact_splits=max_exact_splits, seed=seed)

    se_delta = t_welch = df_welch = p_welch = None
    t_mod = p_mod = None
    if n_a >= 2 and n_b >= 2:
        var_a = float(np.var(a, ddof=1))
        var_b = float(np.var(b, ddof=1))
        se_delta, t_welch, df_welch, p_welch = _welch_t(
            mean_a, var_a, n_a, float(n_a - 1), mean_b, var_b, n_b, float(n_b - 1)
        )
        if prior_var is not None and prior_var > 0.0 and prior_df > 0.0:
            mod_var_a = ((n_a - 1) * var_a + prior_df * prior_var) / ((n_a - 1) + prior_df)
            mod_var_b = ((n_b - 1) * var_b + prior_df * prior_var) / ((n_b - 1) + prior_df)
            _, t_mod, _, p_mod = _welch_t(
                mean_a,
                mod_var_a,
                n_a,
                float(n_a - 1) + prior_df,
                mean_b,
                mod_var_b,
                n_b,
                float(n_b - 1) + prior_df,
            )
        else:
            t_mod, p_mod = t_welch, p_welch

    def _r(x: float | None, ndigits: int = 4) -> float | None:
        return round(float(x), ndigits) if x is not None and math.isfinite(float(x)) else None

    return {
        "a": stats_a,
        "b": stats_b,
        "delta": _r(delta, 4),
        "se_delta": _r(se_delta, 4),
        "t_welch": _r(t_welch, 3),
        "df_welch": _r(df_welch, 2),
        "p_welch": _r(p_welch, 6),
        "t_mod": _r(t_mod, 3),
        "p_mod": _r(p_mod, 6),
        "p_perm": _r(p_perm, 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_prob": _r(win_prob, 4),
    }


def compare_binary_counts(k_a: int, n_a: int, k_b: int, n_b: int) -> dict[str, float | int | None]:
    """Two-sided Fisher's exact test comparing hit counts ``k_b / n_b`` vs ``k_a / n_a``."""
    if n_a <= 0 or n_b <= 0:
        return {"k_a": k_a, "n_a": n_a, "k_b": k_b, "n_b": n_b, "rate_a": None, "rate_b": None, "delta": None, "p_fisher": None}
    rate_a = k_a / n_a
    rate_b = k_b / n_b
    _, p_val = stats.fisher_exact([[k_a, n_a - k_a], [k_b, n_b - k_b]], alternative="two-sided")
    return {
        "k_a": int(k_a),
        "n_a": int(n_a),
        "k_b": int(k_b),
        "n_b": int(n_b),
        "rate_a": round(rate_a, 4),
        "rate_b": round(rate_b, 4),
        "delta": round(rate_b - rate_a, 4),
        "p_fisher": round(float(p_val), 6),
    }


def _sign_flip_permutation_p(diffs: np.ndarray, *, max_exact: int = 65536, n_mc: int = 20000, seed: int = 0) -> float | None:
    """Exact two-sided paired sign-flip p-value across scene-level mean differences ``diffs``."""
    m = int(diffs.size)
    if m < 1:
        return None
    obs = abs(float(np.mean(diffs)))
    if obs <= 1e-15:
        return 1.0
    tol = obs - 1e-12
    if m <= int(math.log2(max_exact)):
        n_flips = 1 << m
        bits = ((np.arange(n_flips, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        means = np.abs((signs * diffs[None, :]).mean(axis=1))
        return float(np.count_nonzero(means >= tol) / n_flips)
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, m))
    means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((1 + int(np.count_nonzero(means >= tol))) / (n_mc + 1))


def _extract_episode_value(row: dict, metric: str) -> float | None:
    if metric in ("reward", "reward_dense", "success"):
        v = row.get(metric)
        return float(v) if v is not None else None
    rl = row.get("rl") or {}
    if metric in rl and rl[metric] is not None:
        return float(rl[metric])
    return None


def _episode_stage_flags(row: dict) -> tuple[bool, bool, bool]:
    """Return ``(contacted, lifted, placed)`` booleans for a single episode row."""
    rl = row.get("rl")
    if rl:
        contacted = float(rl.get("contact_s", 0.0) or 0.0) > 0.0
        lifted = float(rl.get("lifted_s", 0.0) or 0.0) > 0.0
        placed = float(rl.get("placed_fraction", 0.0) or 0.0) > 0.0 or bool(row.get("success"))
        return contacted, lifted, placed
    stage = str(row.get("stage") or "")
    placed = bool(row.get("success")) or stage in ("inside", "inserted", "placed")
    lifted = placed or stage in ("lifted", "transport", "over", "at_peg", "on_peg")
    contacted = lifted or stage == "contact"
    return contacted, lifted, placed


def compare_sim_summaries(
    summary_a: dict,
    summary_b: dict,
    *,
    metric: str = "ret",
    prior_df: float = 1.0,
) -> dict:
    """Compare two ``sim/summary.json`` payloads scene-by-scene, per-tier, and across scenes."""
    rows_a = [r for r in summary_a.get("rows", []) if r.get("success") is not None]
    rows_b = [r for r in summary_b.get("rows", []) if r.get("success") is not None]

    by_scene_a: dict[str, list[dict]] = defaultdict(list)
    by_scene_b: dict[str, list[dict]] = defaultdict(list)
    scene_tier: dict[str, str] = {}
    for r in rows_a:
        base = r.get("base") or r["layout"]
        by_scene_a[base].append(r)
        scene_tier[base] = r.get("tier") or ""
    for r in rows_b:
        base = r.get("base") or r["layout"]
        by_scene_b[base].append(r)
        scene_tier.setdefault(base, r.get("tier") or "")

    shared_scenes = sorted(set(by_scene_a) & set(by_scene_b), key=lambda s: (scene_tier.get(s, ""), s))

    # Compute per-tier empirical-Bayes baseline variance (median positive within-scene variance across both runs)
    tier_vars: dict[str, list[float]] = defaultdict(list)
    for by_s in (by_scene_a, by_scene_b):
        for s in shared_scenes:
            vals = [v for r in by_s[s] if (v := _extract_episode_value(r, metric)) is not None]
            if len(vals) >= 2:
                v_s = float(np.var(vals, ddof=1))
                if v_s > 1e-8:
                    tier_vars[scene_tier[s]].append(v_s)
    all_pos_vars = [v for vs in tier_vars.values() for v in vs]
    global_prior = float(np.median(all_pos_vars)) if all_pos_vars else None
    tier_prior = {
        t: (float(np.median(vs)) if vs else global_prior)
        for t in {scene_tier[s] for s in shared_scenes}
        for vs in [tier_vars.get(t, [])]
    }

    scenes_out = []
    for idx, scene in enumerate(shared_scenes):
        tier = scene_tier[scene]
        vals_a = [v for r in by_scene_a[scene] if (v := _extract_episode_value(r, metric)) is not None]
        vals_b = [v for r in by_scene_b[scene] if (v := _extract_episode_value(r, metric)) is not None]
        cmp = compare_two_samples(
            vals_a,
            vals_b,
            prior_var=tier_prior.get(tier),
            prior_df=prior_df,
            seed=idx,
        )
        flags_a = [_episode_stage_flags(r) for r in by_scene_a[scene]]
        flags_b = [_episode_stage_flags(r) for r in by_scene_b[scene]]
        lift_cmp = compare_binary_counts(
            sum(1 for _, lf, _ in flags_a if lf),
            len(flags_a),
            sum(1 for _, lf, _ in flags_b if lf),
            len(flags_b),
        )
        place_cmp = compare_binary_counts(
            sum(1 for _, _, pl in flags_a if pl),
            len(flags_a),
            sum(1 for _, _, pl in flags_b if pl),
            len(flags_b),
        )
        scenes_out.append(
            {
                "scene": scene,
                "tier": tier,
                "values_a": [round(v, 4) for v in vals_a],
                "values_b": [round(v, 4) for v in vals_b],
                **cmp,
                "lift": lift_cmp,
                "place": place_cmp,
            }
        )

    q_perm = benjamini_hochberg([s["p_perm"] for s in scenes_out])
    q_mod = benjamini_hochberg([s["p_mod"] for s in scenes_out])
    q_welch = benjamini_hochberg([s["p_welch"] for s in scenes_out])
    for s, qp, qm, qw in zip(scenes_out, q_perm, q_mod, q_welch, strict=True):
        s["q_perm"] = qp
        s["q_mod"] = qm
        s["q_welch"] = qw

    def _rollup(subset: list[dict]) -> dict:
        valid = [s for s in subset if s["delta"] is not None]
        if not valid:
            return {"n_scenes": 0}
        L = len(valid)
        mean_a = sum(float(s["a"]["mean"]) for s in valid) / L
        mean_b = sum(float(s["b"]["mean"]) for s in valid) / L
        diffs = np.asarray([float(s["delta"]) for s in valid], dtype=np.float64)
        delta = float(np.mean(diffs))

        se_a = pooled_mean_se([s["a"]["se"] for s in valid], L)
        se_b = pooled_mean_se([s["b"]["se"] for s in valid], L)
        se_seed = z_seed = p_seed = None
        if se_a is not None and se_b is not None:
            se_seed = math.sqrt(se_a * se_a + se_b * se_b)
            if se_seed > 1e-15:
                z_seed = delta / se_seed
                p_seed = float(2.0 * stats.norm.sf(abs(z_seed)))

        se_paired = t_paired = p_paired = p_signflip = None
        if L >= 2:
            sd_d = float(np.std(diffs, ddof=1))
            se_paired = sd_d / math.sqrt(L)
            if se_paired > 1e-15:
                t_paired = delta / se_paired
                p_paired = float(2.0 * stats.t.sf(abs(t_paired), df=L - 1))
            p_signflip = _sign_flip_permutation_p(diffs)

        scene_wins = int(sum(1 for d in diffs if d > 1e-9))
        scene_losses = int(sum(1 for d in diffs if d < -1e-9))
        scene_ties = L - scene_wins - scene_losses

        return {
            "n_scenes": L,
            "mean_a": round(mean_a, 4),
            "se_a": se_a,
            "mean_b": round(mean_b, 4),
            "se_b": se_b,
            "delta": round(delta, 4),
            "se_seed": round(se_seed, 4) if se_seed is not None else None,
            "z_seed": round(z_seed, 3) if z_seed is not None else None,
            "p_seed": round(p_seed, 6) if p_seed is not None else None,
            "se_paired": round(se_paired, 4) if se_paired is not None else None,
            "t_paired": round(t_paired, 3) if t_paired is not None else None,
            "p_paired": round(p_paired, 6) if p_paired is not None else None,
            "p_signflip": round(p_signflip, 6) if p_signflip is not None else None,
            "scene_wins": scene_wins,
            "scene_ties": scene_ties,
            "scene_losses": scene_losses,
        }

    tiers_present = []
    for s in scenes_out:
        if s["tier"] not in tiers_present:
            tiers_present.append(s["tier"])
    tiers_rollup = {t: _rollup([s for s in scenes_out if s["tier"] == t]) for t in tiers_present}
    overall_rollup = _rollup(scenes_out)

    return {
        "metric": metric,
        "prior_df": prior_df,
        "overall": overall_rollup,
        "tiers": tiers_rollup,
        "scenes": scenes_out,
        "only_a": sorted(set(by_scene_a) - set(by_scene_b)),
        "only_b": sorted(set(by_scene_b) - set(by_scene_a)),
    }
