"""One-shot critic probe on held-brick ``lego_hold`` sim scenes: does Q(s, c, a) know the board coordinate in c?

For every captured scene (``capture.py``) and critic checkpoint:

1. **Slot Q-map** - IK ``reach`` chunks carrying the held brick to a hover point over EVERY same-orientation stud span
   on the board; score each with ``Q(s, c, a)`` under several captions that differ ONLY in the ``(x1, y1)-(x2, y2)``
   coordinate (true target, matched L/R pair target, a 3x3 sweep over the board).
2. **Heading ring** - 16 fixed-length (5 cm) XY steps; best heading vs bearing to the caption target.
3. **Gradient field** - one un-gated Sobolev ascent step ``a* = a_0 + Delta(grad_a Q)`` from several ``a_0`` (hold,
   headings, reach-to-slot subset); terminal fingertip shift vs direction to the caption target, and how the shift
   changes when only the caption coordinate changes.

Usage:
    uv run python -m lerobot.rl.flowdpg.lego_hold_probe.run \
        --ckpts outputs/runs/flowdpg-critic-lego-v1/checkpoints/000600,outputs/runs/flowdpg-critic-lego-v1/checkpoints/001600
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from lerobot.policies.flux3.f3.video_vae import load_video_vae
from lerobot.rl.flowdpg.episodes import render_critic_caption
from lerobot.rl.flowdpg.lego_hold_probe.candidates import (
    brick_targets_to_tcp_targets,
    build_chunks,
    chunk_tip_path,
    fingertip_world,
    headings_targets,
)
from lerobot.rl.flowdpg.lego_hold_probe.capture import DEFAULT_OUT as CAPTURE_DIR
from lerobot.rl.flowdpg.lego_hold_probe.capture import all_same_orientation_spans, load_capture
from lerobot.rl.flowdpg.lego_hold_probe.obs import RawHistory, build_obs_inputs
from lerobot.rl.flowdpg.lego_hold_probe.score import CriticProbe
from lerobot.rl.flowdpg.trainer import CaptionContextCache, load_critic_checkpoint
from lerobot.robots.rebot_b601_sim.lego_task import LegoPlacement
from lerobot.robots.rebot_b601_sim.tasks import LEGO_HOLD_LAYOUTS

logger = logging.getLogger(__name__)
COORD_RE = re.compile(r"\(-?\d+, -?\d+\)-\(-?\d+, -?\d+\)")
PITCH = 0.008
HOVER_CLEARANCE_M = 0.02

# Matched counterfactual partners (same start state; only the caption target differs).
PAIRS = {
    "lego_hold_h_left_2x2": "lego_hold_h_right_2x2",
    "lego_hold_h_left_near_2x4": "lego_hold_h_right_far_2x4",
    "lego_hold_v_west_near_2x2": "lego_hold_v_east_near_2x2",
    "lego_hold_v_west_far_2x6": "lego_hold_v_east_far_2x4",
    "lego_hold_off_further_left": "lego_hold_off_back_right",
    "lego_hold_rot_left_2x4": "lego_hold_rot_right_2x4",
    "lego_hold_top_color_left": "lego_hold_top_color_right",
    "lego_hold_top_same_left": "lego_hold_top_same_right",
}
PAIRS.update({v: k for k, v in list(PAIRS.items())})


# ----------------------------------------------------------------------------------------------------------------------
# Scene preparation (critic-independent)
# ----------------------------------------------------------------------------------------------------------------------
def _sweep_spans(spans: list[dict], k: int = 3) -> list[int]:
    """Indices of a k x k grid of ON-BOARD spans spread over the board (by board-local xy quantiles)."""
    on_idx = [i for i, s in enumerate(spans) if bool(s.get("on_board", True))]
    if not on_idx:
        on_idx = list(range(len(spans)))
    xy = np.array([spans[i]["board_local_xy"] for i in on_idx])
    out = []
    for qx in np.linspace(0.08, 0.92, k):
        for qy in np.linspace(0.1, 0.9, k):
            goal = np.array([np.quantile(xy[:, 0], qx), np.quantile(xy[:, 1], qy)])
            pick_local = int(np.argmin(np.linalg.norm(xy - goal, axis=1)))
            out.append(on_idx[pick_local])
    return sorted(set(out))


def prepare_scene(layout: str, capture_dir: Path, gripper_cmd: float | None, *, off_board_margin: int = 2) -> dict:
    cap = load_capture(capture_dir / layout)
    meta = cap["meta"]
    cur = cap["pos"][-1].astype(np.float64)
    tcp0 = fingertip_world(cur)
    brick0 = np.asarray(meta["brick"]["pos"], dtype=np.float64)

    pair_sub_override: str | None = meta.get("pair_subtask")
    partner = PAIRS.get(layout)
    if isinstance(meta.get("pair_placement"), dict) and meta["pair_placement"].get("span") is not None:
        p_span = list(meta["pair_placement"]["span"])
    elif partner and (capture_dir / f"{partner}.json").is_file():
        partner_meta = json.loads((capture_dir / f"{partner}.json").read_text())
        p_span = partner_meta["placement"]["span"]
        pair_sub_override = pair_sub_override or partner_meta.get("subtask")
    else:
        p_span = None

    # Ensure spans match the requested off-board halo (recomputing whenever saved margin differs)
    raw_spans = meta["spans"]
    has_halo = any(not bool(s.get("on_board", True)) for s in raw_spans)
    saved_margin = int(meta.get("off_board_margin", 2)) if has_halo else 0
    if int(off_board_margin) != saved_margin:
        pl_d = meta["placement"]
        pl_obj = LegoPlacement(
            body=pl_d["body"],
            piece=pl_d["piece"],
            span=tuple(pl_d["span"]),
            open_xy=tuple(pl_d["open_xy"]) if pl_d.get("open_xy") else None,
            layer=int(pl_d.get("layer", 1)),
            on_top_of=pl_d.get("on_top_of"),
            location=pl_d.get("location"),
            grasp_side=pl_d.get("grasp_side"),
        )
        occ = {k: {tuple(rc) for rc in v} for k, v in (meta.get("occupied_studs") or {}).items()}
        raw_spans = all_same_orientation_spans(
            pl_obj,
            np.asarray(meta["board"]["pos"], dtype=np.float64),
            np.asarray(meta["board"]["xmat"], dtype=np.float64),
            occ,
            off_board_margin=int(off_board_margin),
        )

    stacked = int(meta["placement"]["layer"]) > 1  # layer-2 targets sit on occupied studs by construction
    spans = [
        s for s in raw_spans
        if s["is_target"] or list(s["span"]) == list(p_span or [])
        or (not s["overlaps_corner"] and (stacked or not s["occupied_by"]))
    ]
    tgt_i = next(i for i, s in enumerate(spans) if s["is_target"])

    # Slot reach chunks: brick centre to (slot xy, slot z + hover clearance) across board + off-board halo
    brick_goals = np.array([s["world_center"] for s in spans], dtype=np.float64)
    brick_goals[:, 2] += HOVER_CLEARANCE_M
    tcp_goals = brick_targets_to_tcp_targets(brick_goals, tcp0, brick0)
    slot_chunks, slot_info = build_chunks(cur, tcp_goals, mode="reach", gripper_cmd=gripper_cmd, return_info=True)
    ok = np.asarray(slot_info.reachable, dtype=bool)
    on_board = np.array([bool(s.get("on_board", True)) for s in spans], dtype=bool)

    head_tg, head_deg = headings_targets(tcp0, n=16, radius=0.05)
    head_chunks = build_chunks(cur, head_tg, mode="step", step_m=0.05, gripper_cmd=gripper_cmd)
    hold_chunk = build_chunks(cur, tcp0[None], mode="hold", gripper_cmd=gripper_cmd)

    # Captions: true target, counterfactual pair target, and 3x3 on-board sweep
    true_sub = meta["subtask"]
    cap_specs: list[tuple[str, int, str | None]] = [("true", tgt_i, true_sub)]
    if p_span is not None:
        pi = next((i for i, s in enumerate(spans) if list(s["span"]) == list(p_span)), None)
        if pi is not None and pi != tgt_i:
            cap_specs.append(("pair", pi, pair_sub_override))
    used_si = {si for _, si, _ in cap_specs}
    for j, si in enumerate(_sweep_spans(spans)):
        if si not in used_si:
            cap_specs.append((f"sweep{j}", si, None))
            used_si.add(si)
    captions = []
    for name, si, sub_override in cap_specs:
        sub = sub_override if sub_override is not None else COORD_RE.sub(spans[si]["caption_span"], true_sub, count=1)
        captions.append({"name": name, "span_idx": si, "span": spans[si]["span"], "subtask": sub,
                         "caption": render_critic_caption(meta["task"], sub)})
    piece = meta["placement"]["piece"]
    controls = {v: render_critic_caption(meta["task"], f"{v} {piece}") for v in ("release", "push in")}

    # Gradient a_0 set: hold + 16 headings + 12 spread slot reaches (incl. true + pair)
    grad_slot_idx = sorted(set(_sweep_spans(spans, 3) + [tgt_i] + [c["span_idx"] for c in captions if c["name"] == "pair"]))
    grad_slot_idx = [i for i in grad_slot_idx if ok[i]]

    hist = RawHistory(cap["top"], cap["wrist"], cap["wrist_depth"], cap["pos"], cap["torque"])
    return dict(
        layout=layout, meta=meta, hist=hist, cur=cur, tcp0=tcp0, brick0=brick0, spans=spans, tgt_i=tgt_i,
        slot_chunks=slot_chunks, slot_ok=ok, slot_on_board=on_board, slot_brick_goal=brick_goals,
        slot_frac=np.asarray(slot_info.fraction),
        head_chunks=head_chunks, head_deg=np.asarray(head_deg), head_tg=head_tg, hold_chunk=hold_chunk,
        captions=captions, controls=controls, grad_slot_idx=grad_slot_idx,
    )


# ----------------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------------
def _angle_deg(v: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _wrap(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def slot_metrics(q: np.ndarray, ok: np.ndarray, goals_xy: np.ndarray, tgt_xy: np.ndarray) -> dict:
    qv, g = q[ok], goals_xy[ok]
    d = np.linalg.norm(g - tgt_xy, axis=1)
    am = int(np.argmax(qv))
    t_idx = int(np.argmin(d))
    rank_pct = float((qv > qv[t_idx]).mean())  # 0 = target slot is the best
    rho = float(spearmanr(qv, -d).correlation) if np.std(qv) > 0 else 0.0
    return dict(argmax_err_studs=float(d[am] / PITCH), target_rank_frac=rank_pct, spearman_q_vs_negdist=rho,
                q_range=float(qv.max() - qv.min()), q_target=float(qv[t_idx]), q_best=float(qv[am]))


def heading_metrics(qh: np.ndarray, head_deg: np.ndarray, bearing: float) -> dict:
    best = float(head_deg[int(np.argmax(qh))])
    w = qh - qh.mean()
    res = np.array([np.sum(w * np.cos(np.radians(head_deg))), np.sum(w * np.sin(np.radians(head_deg)))])
    mean_dir = _angle_deg(res)
    return dict(best_heading_err_deg=abs(_wrap(best - bearing)), resultant_heading_err_deg=abs(_wrap(mean_dir - bearing)),
                q_range=float(qh.max() - qh.min()))


# ----------------------------------------------------------------------------------------------------------------------
# Per-checkpoint probe
# ----------------------------------------------------------------------------------------------------------------------
def probe_checkpoint(ckpt: Path, scenes: list[dict], out_dir: Path, dev: torch.device, obs_cache: dict) -> dict:
    critic, cfg, ts = load_critic_checkpoint(ckpt, device=dev)
    critic.v_head.float()
    critic.q1_head.float()
    cc = CaptionContextCache(cfg, text_stem=ts, dtype=torch.bfloat16)
    all_caps = {c["caption"] for s in scenes for c in s["captions"]} | {v for s in scenes for v in s["controls"].values()}
    cc.warm_and_offload(all_caps, device=dev)
    probe = CriticProbe(critic, cfg, cc, dev)
    vae = None
    step_tag = ckpt.name
    results = {}
    for sc in scenes:
        lay = sc["layout"]
        if lay not in obs_cache:
            vae = vae or load_video_vae(cfg.video_vae_id, device=dev, compile_model=False)
            obs_cache[lay] = {k: v.cpu() for k, v in build_obs_inputs(sc["hist"], cfg, vae, dev).items()}
        obs = {k: v.to(dev) for k, v in obs_cache[lay].items()}
        cur = sc["cur"]
        tip_end_a0 = {
            "hold": sc["tcp0"][None],
            "head": np.stack([chunk_tip_path(c)[-1] for c in sc["head_chunks"]]),
            "slot": np.stack([chunk_tip_path(sc["slot_chunks"][i])[-1] for i in sc["grad_slot_idx"]]),
        }
        a0_sets = {"hold": sc["hold_chunk"], "head": sc["head_chunks"], "slot": sc["slot_chunks"][sc["grad_slot_idx"]]}

        per_cap = []
        for c in sc["captions"]:
            om = probe.observe(obs, c["caption"])
            q_slot, v = probe.q_values(om, sc["slot_chunks"], cur)
            q_head, _ = probe.q_values(om, sc["head_chunks"], cur)
            q_hold, _ = probe.q_values(om, sc["hold_chunk"], cur)
            tgt_xy = np.asarray(sc["spans"][c["span_idx"]]["world_center"][:2])
            bearing = _angle_deg(tgt_xy - sc["brick0"][:2])
            rec = dict(name=c["name"], span=c["span"], span_idx=c["span_idx"], subtask=c["subtask"], v=v, q_hold=float(q_hold[0]),
                       q_slot=q_slot.tolist(), q_head=q_head.tolist(),
                       slot=slot_metrics(q_slot, sc["slot_ok"], sc["slot_brick_goal"][:, :2], tgt_xy),
                       head=heading_metrics(q_head, sc["head_deg"], bearing))
            # Gradient field: terminal fingertip shift of a* - a_0 vs direction to this caption's target
            grads = {}
            for gname, a0 in a0_sets.items():
                pr = probe.proposals(om, a0, cur, trust_mult=3.0, gated=False)
                tip_star = np.stack([chunk_tip_path(p)[-1] for p in pr["proposed"]])
                shift = tip_star - tip_end_a0[gname]
                to_tgt = (tgt_xy + (sc["tcp0"][:2] - sc["brick0"][:2]))[None] - tip_end_a0[gname][:, :2]
                cos = np.sum(shift[:, :2] * to_tgt, 1) / (np.linalg.norm(shift[:, :2], axis=1) * np.linalg.norm(to_tgt, axis=1) + 1e-9)
                grads[gname] = dict(shift_mm=(shift * 1000).tolist(), cos_to_target=cos.tolist(),
                                    mean_cos=float(np.mean(cos)), frac_pos=float(np.mean(cos > 0)),
                                    dq=(pr["q1"] - pr["q0"]).tolist(), knorm=pr["arm_knorm"].tolist())
            rec["grad"] = grads
            per_cap.append(rec)

        # Caption-specific residual maps: Q_c - mean_c' Q_c' (removes caption-independent action preference)
        Q = np.array([r["q_slot"] for r in per_cap])
        resid = Q - Q.mean(0, keepdims=True)
        for r, res in zip(per_cap, resid, strict=True):
            tgt_xy = np.asarray(sc["spans"][r["span_idx"]]["world_center"][:2])
            r["resid"] = slot_metrics(res, sc["slot_ok"], sc["slot_brick_goal"][:, :2], tgt_xy) if len(per_cap) > 1 else {}
            r["q_resid"] = res.tolist()

        # Gradient caption contrast: does the shift difference (c_i - c_true) point from true target toward c_i target?
        base = per_cap[0]
        for r in per_cap[1:]:
            d_t = np.asarray(sc["spans"][r["span_idx"]]["world_center"][:2]) - np.asarray(sc["spans"][sc["tgt_i"]]["world_center"][:2])
            contrast = {}
            for gname in a0_sets:
                ds = np.asarray(r["grad"][gname]["shift_mm"])[:, :2] - np.asarray(base["grad"][gname]["shift_mm"])[:, :2]
                cs = ds @ d_t / (np.linalg.norm(ds, axis=1) * np.linalg.norm(d_t) + 1e-9)
                contrast[gname] = dict(mean_cos=float(cs.mean()), frac_pos=float((cs > 0).mean()),
                                       mean_diff_mm=float(np.linalg.norm(ds, axis=1).mean()))
            r["grad_contrast_vs_true"] = contrast

        # Caption x action confusion matrix: M[i, j] = Q(reach to target_j | caption_i). Double-centering removes the
        # caption-only (row) and action-only (column) effects; a coordinate-grounded critic has a positive diagonal.
        conf = {}
        cidx = [r["span_idx"] for r in per_cap]
        if len(cidx) > 1 and all(sc["slot_ok"][i] for i in cidx):
            M = Q[:, cidx]
            Mc = M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()
            k = len(cidx)
            off = Mc[~np.eye(k, dtype=bool)]
            conf = dict(
                k=k, M=M.tolist(),
                diag_minus_off=float(np.diag(Mc).mean() - off.mean()),
                row_argmax_is_diag=float(np.mean(np.argmax(Mc, 1) == np.arange(k))),
                col_argmax_is_diag=float(np.mean(np.argmax(Mc, 0) == np.arange(k))),
                chance=1.0 / k,
                interaction_std=float(Mc.std()), action_effect_std=float(M.mean(0).std()), caption_effect_std=float(M.mean(1).std()),
            )
        ctrl = {}
        for k_, cap in sc["controls"].items():
            om = probe.observe(obs, cap)
            qh, v = probe.q_values(om, sc["hold_chunk"], cur)
            ctrl[k_] = dict(v=v, q_hold=float(qh[0]))
        res_l = dict(layout=lay, subtask=sc["meta"]["subtask"], captions=per_cap, controls=ctrl, confusion=conf)
        results[lay] = res_l
        plot_scene(sc, res_l, out_dir / step_tag / f"{lay}.png", step_tag)
        t = per_cap[0]
        logger.info("[%s] %-28s V=%+.3f slot argmax err %.1f studs, rank %.2f, rho %+.2f | head err %.0f deg | grad cos(hold) %+.2f",
                    step_tag, lay, t["v"], t["slot"]["argmax_err_studs"], t["slot"]["target_rank_frac"],
                    t["slot"]["spearman_q_vs_negdist"], t["head"]["best_heading_err_deg"], t["grad"]["hold"]["mean_cos"])
    del critic
    torch.cuda.empty_cache()
    (out_dir / step_tag).mkdir(parents=True, exist_ok=True)
    (out_dir / step_tag / "results.json").write_text(json.dumps(results))
    return results


# ----------------------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------------------
def plot_scene(sc: dict, res: dict, path: Path, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    caps = res["captions"][:4]
    fig, axes = plt.subplots(2, len(caps), figsize=(4.6 * len(caps), 9.2), squeeze=False)
    ok = sc["slot_ok"]
    g = sc["slot_brick_goal"]
    for j, r in enumerate(caps):
        for row, key, title in ((0, "q_slot", "Q(s,c,reach->slot)"), (1, "q_resid", "Q - mean over captions")):
            ax = axes[row, j]
            q = np.asarray(r[key])
            # plot with robot-forward (+X) up and +Y (left) to the left
            sca = ax.scatter(-g[ok, 1], g[ok, 0], c=q[ok], cmap="viridis", s=55, marker="s")
            plt.colorbar(sca, ax=ax, fraction=0.04)
            tx = sc["spans"][r["span_idx"]]["world_center"]
            ax.scatter([-tx[1]], [tx[0]], marker="*", s=320, c="red", edgecolors="k", label="caption target", zorder=5)
            am = np.flatnonzero(ok)[int(np.argmax(q[ok]))]
            ax.scatter([-g[am, 1]], [g[am, 0]], marker="X", s=160, c="orange", edgecolors="k", label="argmax", zorder=5)
            b = sc["brick0"]
            ax.scatter([-b[1]], [b[0]], marker="o", s=90, c="white", edgecolors="k", label="brick now", zorder=5)
            if row == 0:
                # heading ring colored by Q, gradient arrows from hold and slot a_0
                qh = np.asarray(r["q_head"])
                ht = sc["head_tg"] - sc["tcp0"] + b
                ax.scatter(-ht[:, 1], ht[:, 0], c=qh, cmap="magma", s=30, zorder=4)
                for gname, starts in (("hold", b[None]), ("slot", g[sc["grad_slot_idx"]])):
                    sh = np.asarray(r["grad"][gname]["shift_mm"])[:, :2]
                    n = np.linalg.norm(sh, axis=1, keepdims=True) + 1e-9
                    u = sh / n * 0.012
                    ax.quiver(-starts[:, 1], starts[:, 0], -u[:, 1], u[:, 0], angles="xy", scale_units="xy", scale=1,
                              color="cyan" if gname == "slot" else "magenta", width=0.006, zorder=6)
                m = r["slot"]
                ax.set_title(f"{r['name']}: {r['span']}\nV={r['v']:+.3f} argmax err {m['argmax_err_studs']:.1f} studs, "
                             f"rank {m['target_rank_frac']:.2f}, rho {m['spearman_q_vs_negdist']:+.2f}\n"
                             f"grad cos(hold) {r['grad']['hold']['mean_cos']:+.2f}, slots {r['grad']['slot']['mean_cos']:+.2f}",
                             fontsize=8)
            else:
                m = r.get("resid") or {}
                ax.set_title(f"{title}\nresid argmax err {m.get('argmax_err_studs', float('nan')):.1f} studs, "
                             f"rho {m.get('spearman_q_vs_negdist', float('nan')):+.2f}", fontsize=8)
            ax.set_aspect("equal")
            ax.set_xlabel("-Y world (m)  [robot's right ->]")
            ax.set_ylabel("X world (m)  [forward]")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"{tag} | {res['layout']} | {res['subtask']}\n"
                 "squares = Q of reach chunk to that slot, ring = 5 cm heading steps, arrows = grad_a Q tip shift "
                 "(magenta from hold, cyan from slot reaches)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarize(all_res: dict[str, dict], out_dir: Path) -> str:
    lines = ["| ckpt | caption | V | slot argmax err (studs) | target rank frac | rho(Q,-dist) | resid rho | heading err (deg) | grad cos hold | grad cos slots | grad contrast cos |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    agg = {}
    for tag, res in all_res.items():
        groups: dict[str, list] = {}
        for lay, r in res.items():
            for c in r["captions"]:
                key = "true" if c["name"] == "true" else ("pair" if c["name"] == "pair" else "sweep")
                groups.setdefault(key, []).append(c)
        for key in ("true", "pair", "sweep"):
            cs = groups.get(key, [])
            if not cs:
                continue
            row = dict(
                n=len(cs),
                v=np.mean([c["v"] for c in cs]),
                am=np.median([c["slot"]["argmax_err_studs"] for c in cs]),
                rank=np.mean([c["slot"]["target_rank_frac"] for c in cs]),
                rho=np.mean([c["slot"]["spearman_q_vs_negdist"] for c in cs]),
                rrho=np.mean([c["resid"].get("spearman_q_vs_negdist", np.nan) for c in cs]),
                head=np.mean([c["head"]["best_heading_err_deg"] for c in cs]),
                gh=np.mean([c["grad"]["hold"]["mean_cos"] for c in cs]),
                gs=np.mean([c["grad"]["slot"]["mean_cos"] for c in cs]),
                gc=np.nanmean([c.get("grad_contrast_vs_true", {}).get("slot", {}).get("mean_cos", np.nan) for c in cs]) if key != "true" else np.nan,
            )
            agg[f"{tag}/{key}"] = row
            lines.append(f"| {tag} | {key} (n={row['n']}) | {row['v']:+.3f} | {row['am']:.1f} | {row['rank']:.2f} | {row['rho']:+.2f} | "
                         f"{row['rrho']:+.2f} | {row['head']:.0f} | {row['gh']:+.2f} | {row['gs']:+.2f} | {row['gc']:+.2f} |")
    lines += ["", "| ckpt | layouts | diag - offdiag (dbl-centered Q) | row argmax = diag | col argmax = diag | chance | interaction std | action-effect std | caption-effect std |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, res in all_res.items():
        cs = [r["confusion"] for r in res.values() if r.get("confusion")]
        if not cs:
            continue
        f = lambda k: float(np.mean([c[k] for c in cs]))  # noqa: E731
        agg[f"{tag}/confusion"] = {k: f(k) for k in ("diag_minus_off", "row_argmax_is_diag", "col_argmax_is_diag", "chance", "interaction_std", "action_effect_std", "caption_effect_std")}
        lines.append(f"| {tag} | {len(cs)} | {f('diag_minus_off'):+.2e} | {f('row_argmax_is_diag'):.2f} | {f('col_argmax_is_diag'):.2f} | {f('chance'):.2f} | "
                     f"{f('interaction_std'):.1e} | {f('action_effect_std'):.1e} | {f('caption_effect_std'):.1e} |")
    txt = "\n".join(lines)
    (out_dir / "summary.md").write_text(txt + "\n")
    (out_dir / "summary.json").write_text(json.dumps({k: {kk: float(vv) for kk, vv in v.items()} for k, v in agg.items()}, indent=1))
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="outputs/runs/flowdpg-critic-lego-v1/checkpoints/000600,outputs/runs/flowdpg-critic-lego-v1/checkpoints/001600")
    ap.add_argument("--layouts", default="all")
    ap.add_argument("--captures", default=str(CAPTURE_DIR))
    ap.add_argument("--out", default="outputs/analysis/critic_lego_hold/probe")
    ap.add_argument("--gripper_cmd", default="present", help="'present' (= cur reading, as in real teleop moves) or a float")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    layouts = list(LEGO_HOLD_LAYOUTS) if args.layouts == "all" else args.layouts.split(",")
    grip = None if args.gripper_cmd == "present" else float(args.gripper_cmd)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = [prepare_scene(l, Path(args.captures), grip) for l in layouts]
    logger.info("prepared %d scenes: %s", len(scenes), [(s["layout"], int(s["slot_ok"].sum()), len(s["captions"])) for s in scenes])
    dev = torch.device("cuda")
    obs_cache: dict = {}
    all_res = {}
    for ck in args.ckpts.split(","):
        all_res[Path(ck).name] = probe_checkpoint(Path(ck), scenes, out_dir, dev, obs_cache)
    print(summarize(all_res, out_dir))


if __name__ == "__main__":
    main()
