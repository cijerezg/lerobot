"""Fast pre-cached horizontal-board ``lego_hold`` MuJoCo coordinate & off-board Q-map probe.

Pre-encodes the 8 horizontal-board held-brick sim observations (``yaw = +90 deg``, yellow ``(0, 0)`` corner at
top-right matching ``lego2``/``lego3``/``lego4``/``rebot_val``) and their on-board + 2-stud off-board halo IK
reach chunks into one compact CPU bundle on disk so ``train_flowdpg_critic.py`` and ``validate_flowdpg_critic.py``
can render side-by-side ``Q(Target A)`` vs ``Q(Target B)`` vs ``ΔQ(A - B)`` board heatmaps in ~2.5 s with zero
VideoVAE/MuJoCo VRAM.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import torch

from lerobot.annotation.corrections.arm import Arm
from lerobot.policies.flux3.f3.video_vae import load_video_vae
from lerobot.rl.flowdpg.config import Flux3CriticConfig
from lerobot.rl.flowdpg.ik_redirects import _get_thread_arm
from lerobot.rl.flowdpg.lego_hold_probe.capture import board_local_to_world, load_capture, project
from lerobot.rl.flowdpg.lego_hold_probe.horiz_captures import HORIZ_CAPTURE_DIR, HORIZ_HOLD_LAYOUTS
from lerobot.rl.flowdpg.lego_hold_probe.obs import build_obs_inputs
from lerobot.rl.flowdpg.lego_hold_probe.run import PAIRS, PITCH, prepare_scene
from lerobot.rl.flowdpg.lego_hold_probe.score import CriticProbe
from lerobot.rl.flowdpg.modeling_critic import Flux3TwinCritic
from lerobot.rl.flowdpg.trainer import CaptionContextCache
from lerobot.robots.rebot_b601_sim.lego_task import BOARD_H, BOARD_NX, BOARD_NY
from lerobot.robots.rebot_b601_sim.tasks import LEGO_HOLD_LAYOUTS

logger = logging.getLogger(__name__)

OFF_BOARD_MARGIN_STUDS = 6
SIM_JOINT_ZERO_OFFSET_DEG = np.array([0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _sim_tip_world(arm: Arm, q_deg: np.ndarray) -> np.ndarray:
    return arm.gripper.fk(np.asarray(q_deg, dtype=np.float64) + SIM_JOINT_ZERO_OFFSET_DEG)[0]


def _board_outline_world_xy(board_pos: np.ndarray, board_xmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(board_corners_4x2_world_xy, yellow_corner_studs_3x2_world_xy)``."""
    hx = 0.5 * BOARD_NX * PITCH
    hy = 0.5 * BOARD_NY * PITCH
    local_corners = [
        [+hx, +hy, BOARD_H],
        [-hx, +hy, BOARD_H],
        [-hx, -hy, BOARD_H],
        [+hx, -hy, BOARD_H],
    ]
    corners = np.array([board_local_to_world(board_pos, board_xmat, c)[:2] for c in local_corners], dtype=np.float64)
    yellow_studs = []
    for ix, iy in ((0, 0), (1, 0), (0, 1)):
        lx = ((BOARD_NX - 1) / 2.0 - ix) * PITCH
        ly = ((BOARD_NY - 1) / 2.0 - iy) * PITCH
        yellow_studs.append(board_local_to_world(board_pos, board_xmat, [lx, ly, BOARD_H])[:2])
    return corners, np.array(yellow_studs, dtype=np.float64)


def _annotated_top_crop(cap: dict, tgt_a_world: np.ndarray, tgt_b_world: np.ndarray | None) -> np.ndarray:
    """Annotate Target A (red) & Target B (cyan) on the top-camera frame and crop cleanly around robot + board."""
    top = cap["top"][-1].copy()
    cam_top = cap["meta"].get("cameras", {}).get("top")
    if cam_top is not None:
        pts_draw: list[tuple[np.ndarray, tuple[int, int, int], str]] = [(tgt_a_world, (239, 68, 68), "A")]
        if tgt_b_world is not None:
            pts_draw.append((tgt_b_world, (6, 182, 212), "B"))
        for pt, col, lbl in pts_draw:
            uv = project(cam_top, np.asarray(pt, dtype=np.float64)[None])[0]
            if np.all(np.isfinite(uv)):
                u_i, v_i = int(round(uv[0])), int(round(uv[1]))
                cv2.circle(top, (u_i, v_i), 11, (15, 15, 15), 3, cv2.LINE_AA)
                cv2.circle(top, (u_i, v_i), 11, col, 2, cv2.LINE_AA)
                cv2.putText(top, lbl, (u_i - 5, v_i + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)
    h, w = top.shape[:2]
    # Crop around robot gripper + horizontal board (centered horizontally, top 78% vertically)
    x0, x1 = int(0.14 * w), int(0.86 * w)
    y0, y1 = int(0.06 * h), int(0.76 * h)
    cropped = top[y0:y1, x0:x1]
    return cv2.resize(cropped, (280, 210), interpolation=cv2.INTER_AREA)


def _resolve_capture_dir_and_layouts(
    cfg: Flux3CriticConfig,
    captures_dir: str | Path | None,
) -> tuple[Path | None, list[str]]:
    """Prefer the horizontal-board (``yaw = +90 deg``) capture suite when present unless overridden explicitly."""
    if captures_dir is not None:
        explicit = Path(captures_dir)
        if explicit.is_dir():
            horiz = [lay for lay in HORIZ_HOLD_LAYOUTS if (explicit / f"{lay}.npz").is_file() and (explicit / f"{lay}.json").is_file()]
            if horiz:
                return explicit, horiz
            legacy = [lay for lay in LEGO_HOLD_LAYOUTS if (explicit / f"{lay}.npz").is_file() and (explicit / f"{lay}.json").is_file()]
            if legacy:
                return explicit, legacy

    if HORIZ_CAPTURE_DIR.is_dir():
        horiz = [
            lay
            for lay in HORIZ_HOLD_LAYOUTS
            if (HORIZ_CAPTURE_DIR / f"{lay}.npz").is_file() and (HORIZ_CAPTURE_DIR / f"{lay}.json").is_file()
        ]
        if horiz:
            return HORIZ_CAPTURE_DIR, horiz

    cfg_dir = Path(cfg.sim_hold_captures_dir)
    if cfg_dir.is_dir():
        for cand_list in (HORIZ_HOLD_LAYOUTS, LEGO_HOLD_LAYOUTS):
            found = [lay for lay in cand_list if (cfg_dir / f"{lay}.npz").is_file() and (cfg_dir / f"{lay}.json").is_file()]
            if found:
                return cfg_dir, found
    return None, []


def _bundle_signature(cfg: Flux3CriticConfig, layouts: list[str], off_board_margin: int) -> str:
    q01_st = cfg.normalization_stats["state"]["q01"] if cfg.normalization_stats else []
    payload = {
        "v": 5,
        "off_board_margin": int(off_board_margin),
        "layouts": layouts,
        "camera_keys": list(cfg.camera_keys),
        "camera_layout": str(cfg.camera_layout),
        "canvas_hw": list(cfg.canvas_hw),
        "image_offsets_frames": list(cfg.image_offsets_frames),
        "obs_offsets_frames": list(cfg.obs_offsets_frames),
        "wrist_depth_offsets_frames": list(cfg.wrist_depth_offsets_frames),
        "use_wrist_depth": bool(cfg.use_wrist_depth),
        "state_q01_head": [round(float(x), 4) for x in list(q01_st)[:4]],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _text_stem_signature(text_stem: Any | None) -> str:
    if text_stem is None:
        return "none"
    h = hashlib.sha1()
    for k, v in sorted(text_stem.state_dict().items()):
        t = v.detach().float().cpu().reshape(-1)
        head = t[: min(64, t.numel())].numpy().tobytes()
        tail = t[max(0, t.numel() - 64) :].numpy().tobytes()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(v.shape)).encode("utf-8"))
        h.update(head)
        h.update(tail)
    return h.hexdigest()[:12]


def load_or_build_sim_hold_bundle(
    cfg: Flux3CriticConfig,
    *,
    captures_dir: str | Path | None = None,
    caption_cache: CaptionContextCache | None = None,
    device: str | torch.device = "cuda",
    off_board_margin: int = OFF_BOARD_MARGIN_STUDS,
) -> dict[str, Any] | None:
    """Load pre-encoded horizontal ``lego_hold`` bundle (+2-stud off-board halo) from ``vae_latent_cache_dir``."""
    if cfg.normalization_stats is None:
        return None

    cap_dir, layouts = _resolve_capture_dir_and_layouts(cfg, captures_dir)
    cand_layouts = layouts if layouts else list(HORIZ_HOLD_LAYOUTS)
    sig = _bundle_signature(cfg, cand_layouts, off_board_margin=off_board_margin)
    cache_dir = Path(cfg.vae_latent_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / f"sim_lego_hold_bundle_{sig}.pt"

    if bundle_path.is_file():
        try:
            bundle = torch.load(str(bundle_path), map_location="cpu", weights_only=False)
            if isinstance(bundle, dict) and bundle.get("signature") == sig and len(bundle.get("scenes", ())) > 0:
                if caption_cache is not None:
                    _inject_or_populate_bundle_captions(bundle, caption_cache, bundle_path, device=device)
                logger.info(
                    "[SimHoldProbe] Loaded cached %d-scene horizontal lego_hold bundle from %s",
                    len(bundle["scenes"]),
                    bundle_path,
                )
                return bundle
        except Exception as exc:
            logger.warning("[SimHoldProbe] Rebuilding bundle after load error (%s)", exc)

    if cap_dir is None or not layouts:
        return None

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    logger.info(
        "[SimHoldProbe] Building %d-scene lego_hold bundle (off_board_margin=%d) from %s on %s ...",
        len(layouts),
        off_board_margin,
        cap_dir,
        dev,
    )
    vae = load_video_vae(cfg.video_vae_id, device=dev, compile_model=False)
    scenes_out: list[dict[str, Any]] = []
    try:
        for lay in layouts:
            sc = prepare_scene(lay, cap_dir, gripper_cmd=None, off_board_margin=off_board_margin)
            raw_cap = load_capture(cap_dir / lay)
            meta = sc["meta"]
            bpos = np.asarray(meta["board"]["pos"], dtype=np.float64)
            bxmat = np.asarray(meta["board"]["xmat"], dtype=np.float64)
            board_corners_xy, yellow_corner_xy = _board_outline_world_xy(bpos, bxmat)

            tgt_a_world = np.asarray(sc["spans"][sc["tgt_i"]]["world_center"], dtype=np.float64)
            pair_cap = next((c for c in sc["captions"] if c["name"] == "pair"), None)
            tgt_b_world = (
                np.asarray(sc["spans"][int(pair_cap["span_idx"])]["world_center"], dtype=np.float64)
                if pair_cap is not None
                else None
            )
            top_thumb = _annotated_top_crop(raw_cap, tgt_a_world, tgt_b_world)

            obs_gpu = build_obs_inputs(sc["hist"], cfg, vae, dev)
            obs_cpu = {k: v.detach().cpu() for k, v in obs_gpu.items()}
            scenes_out.append(
                {
                    "layout": lay,
                    "title": meta.get("title") or lay.replace("lego_hold_", ""),
                    "subtask": meta["subtask"],
                    "pair_subtask": pair_cap["subtask"] if pair_cap is not None else None,
                    "obs_cpu": obs_cpu,
                    "top_thumb": top_thumb,
                    "board_corners_xy": board_corners_xy,
                    "yellow_corner_xy": yellow_corner_xy,
                    "cur": sc["cur"].astype(np.float32),
                    "tcp0": sc["tcp0"].astype(np.float64),
                    "brick0": sc["brick0"].astype(np.float64),
                    "spans": sc["spans"],
                    "tgt_i": int(sc["tgt_i"]),
                    "slot_chunks": sc["slot_chunks"].astype(np.float32),
                    "slot_ok": sc["slot_ok"].astype(bool),
                    "slot_on_board": sc["slot_on_board"].astype(bool),
                    "slot_brick_goal": sc["slot_brick_goal"].astype(np.float64),
                    "hold_chunk": sc["hold_chunk"].astype(np.float32),
                    "captions": sc["captions"],
                    "partner": PAIRS.get(lay),
                }
            )
    finally:
        del vae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    bundle = {
        "signature": sig,
        "off_board_margin": int(off_board_margin),
        "layouts": layouts,
        "scenes": scenes_out,
    }
    if caption_cache is not None:
        _inject_or_populate_bundle_captions(bundle, caption_cache, bundle_path, device=dev, save_on_populate=False)
    tmp_path = cache_dir / f".sim_lego_hold_bundle_{sig}.pt.tmp"
    torch.save(bundle, str(tmp_path))
    tmp_path.replace(bundle_path)
    logger.info("[SimHoldProbe] Saved %d-scene lego_hold bundle -> %s", len(scenes_out), bundle_path)
    return bundle


def _inject_or_populate_bundle_captions(
    bundle: dict[str, Any],
    caption_cache: CaptionContextCache,
    bundle_path: Path,
    *,
    device: str | torch.device = "cuda",
    save_on_populate: bool = True,
) -> None:
    """Seed ``caption_cache`` from precomputed frozen text-stem embeddings in ``bundle``."""
    ts_sig = _text_stem_signature(caption_cache.text_stem)
    saved_embs = bundle.get("caption_embs")
    if isinstance(saved_embs, dict) and bundle.get("text_stem_sig") == ts_sig and len(saved_embs) > 0:
        for cap, pair in saved_embs.items():
            if cap not in caption_cache._cache:
                caption_cache._cache[cap] = (pair[0].to(dtype=caption_cache.dtype), pair[1].to(dtype=torch.bool))
        return

    caps = sim_hold_all_captions(bundle)
    if not caps:
        return
    caption_cache.warm_and_offload(caps, device=device)
    bundle["text_stem_sig"] = ts_sig
    bundle["caption_embs"] = {
        c: (caption_cache._cache[c][0].cpu(), caption_cache._cache[c][1].cpu())
        for c in sorted(caps)
        if c in caption_cache._cache
    }
    if save_on_populate:
        tmp_path = bundle_path.parent / f".{bundle_path.name}.tmp"
        torch.save(bundle, str(tmp_path))
        tmp_path.replace(bundle_path)


def sim_hold_all_captions(bundle: dict[str, Any] | None) -> set[str]:
    if not bundle:
        return set()
    return {c["caption"] for sc in bundle.get("scenes", ()) for c in sc["captions"]}


def evaluate_sim_lego_hold_probe(
    critic: Flux3TwinCritic,
    caption_cache: CaptionContextCache,
    cfg: Flux3CriticConfig,
    bundle: dict[str, Any],
    device: str | torch.device,
    *,
    out_png: str | Path | None = None,
    out_json: str | Path | None = None,
) -> dict[str, float]:
    """Score horizontal ``lego_hold`` board + 2-stud off-board halo Q-maps under Target A vs Target B side-by-side."""
    was_training = critic.training
    critic.eval()
    dev = torch.device(device)
    probe = CriticProbe(critic, cfg, caption_cache, dev)
    arm = _get_thread_arm()

    ca_interactions: list[float] = []
    ca_row_top1: list[float] = []
    raw_argmax_errs: list[float] = []
    resid_argmax_errs: list[float] = []
    off_board_argmax_flags: list[float] = []
    rhos_true: list[float] = []
    resid_rhos_true: list[float] = []
    pair_interactions: list[float] = []
    seen_pairs: set[tuple[str, str]] = set()
    grad_hold_cos: list[float] = []
    grad_pair_contrast_cos: list[float] = []

    scene_summaries: list[dict[str, Any]] = []

    try:
        for sc in bundle["scenes"]:
            lay = sc["layout"]
            obs = {k: v.to(dev, non_blocking=True) for k, v in sc["obs_cpu"].items()}
            cur = sc["cur"]
            ok = sc["slot_ok"]
            on_board = np.asarray(sc.get("slot_on_board", np.ones_like(ok)), dtype=bool)
            goals_xy = sc["slot_brick_goal"][:, :2]
            tcp_minus_brick_xy = sc["tcp0"][:2] - sc["brick0"][:2]

            q_mat_rows: list[np.ndarray] = []
            v_list: list[float] = []
            hold_shift_by_name: dict[str, np.ndarray] = {}

            for c in sc["captions"]:
                om = probe.observe(obs, c["caption"])
                q_slot, v_val = probe.q_values(om, sc["slot_chunks"], cur, batch=64)
                q_mat_rows.append(q_slot)
                v_list.append(v_val)

                if c["name"] in ("true", "pair"):
                    pr = probe.proposals(om, sc["hold_chunk"], cur, trust_mult=3.0, gated=False)
                    tip_end = _sim_tip_world(arm, pr["proposed"][0, -1])
                    hold_shift_by_name[c["name"]] = tip_end - sc["tcp0"]

            q_mat = np.stack(q_mat_rows, axis=0)  # (N_caps, N_slots)
            q_resid = q_mat - q_mat.mean(axis=0, keepdims=True)

            # Target A (true) metrics across all reachable slots (board + 2-stud off-board halo)
            c0 = sc["captions"][0]
            tgt_a_xy = np.asarray(sc["spans"][c0["span_idx"]]["world_center"][:2], dtype=np.float64)
            qv_a = q_mat[0][ok]
            rv_a = q_resid[0][ok]
            gv = goals_xy[ok]
            on_board_ok = on_board[ok]
            dists_a = np.linalg.norm(gv - tgt_a_xy[None, :], axis=1)
            raw_am_a = int(np.argmax(qv_a))
            res_am_a = int(np.argmax(rv_a))
            raw_err_a_st = float(dists_a[raw_am_a] / PITCH)
            res_err_a_st = float(dists_a[res_am_a] / PITCH)
            argmax_a_off_board = not bool(on_board_ok[raw_am_a])
            rho_raw_a = float(spearmanr(qv_a, -dists_a).correlation) if float(np.std(qv_a)) > 1.0e-12 else 0.0
            rho_res_a = float(spearmanr(rv_a, -dists_a).correlation) if float(np.std(rv_a)) > 1.0e-12 else 0.0

            raw_argmax_errs.append(raw_err_a_st)
            resid_argmax_errs.append(res_err_a_st)
            off_board_argmax_flags.append(float(argmax_a_off_board))
            rhos_true.append(rho_raw_a)
            resid_rhos_true.append(rho_res_a)

            # Full K x K double-centered caption x action confusion matrix on on-board targets
            cidx = [int(c["span_idx"]) for c in sc["captions"]]
            diag_minus_off = 0.0
            row_top1 = 0.0
            if len(cidx) > 1 and all(bool(ok[i]) for i in cidx):
                sub_m = q_mat[:, cidx]
                mc = sub_m - sub_m.mean(0, keepdims=True) - sub_m.mean(1, keepdims=True) + sub_m.mean()
                k_c = len(cidx)
                off_vals = mc[~np.eye(k_c, dtype=bool)]
                diag_minus_off = float(np.diag(mc).mean() - off_vals.mean())
                row_top1 = float(np.mean(np.argmax(mc, axis=1) == np.arange(k_c)))
                ca_interactions.append(diag_minus_off)
                ca_row_top1.append(row_top1)

            # Target B (pair) side-by-side Q-map & counterfactual contrast
            pair_idx = next((i_c for i_c, c in enumerate(sc["captions"]) if c["name"] == "pair"), None)
            pair_cap = sc["captions"][pair_idx] if pair_idx is not None else None
            tgt_b_xy: np.ndarray | None = None
            q_slot_b: np.ndarray | None = None
            raw_am_b_xy: np.ndarray | None = None
            raw_err_b_st: float | None = None
            argmax_b_off_board = False
            p_inter: float | None = None

            sh_true = hold_shift_by_name.get("true", np.zeros(3))
            to_true = (tgt_a_xy + tcp_minus_brick_xy) - sc["tcp0"][:2]
            denom_t = float(np.linalg.norm(sh_true[:2]) * np.linalg.norm(to_true))
            cos_hold_true = float(np.dot(sh_true[:2], to_true) / denom_t) if denom_t > 1.0e-9 else 0.0
            grad_hold_cos.append(cos_hold_true)

            cos_contrast: float | None = None
            if pair_cap is not None and pair_idx is not None:
                it = int(c0["span_idx"])
                ip = int(pair_cap["span_idx"])
                tgt_b_xy = np.asarray(sc["spans"][ip]["world_center"][:2], dtype=np.float64)
                q_slot_b = q_mat[pair_idx]
                qv_b = q_slot_b[ok]
                dists_b = np.linalg.norm(gv - tgt_b_xy[None, :], axis=1)
                raw_am_b = int(np.argmax(qv_b))
                raw_am_b_xy = gv[raw_am_b]
                raw_err_b_st = float(dists_b[raw_am_b] / PITCH)
                argmax_b_off_board = not bool(on_board_ok[raw_am_b])
                raw_argmax_errs.append(raw_err_b_st)
                off_board_argmax_flags.append(float(argmax_b_off_board))

                pair_key = (
                    tuple(sorted((lay, str(sc["partner"]))))
                    if sc.get("partner")
                    else (lay, f"{c0['span']}->{pair_cap['span']}")
                )
                p_inter = 0.5 * float((q_mat[0, it] - q_mat[0, ip]) + (q_mat[pair_idx, ip] - q_mat[pair_idx, it]))
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    pair_interactions.append(p_inter)

                sh_pair = hold_shift_by_name.get("pair")
                if sh_pair is not None:
                    d_sh = sh_pair[:2] - sh_true[:2]
                    d_tg = tgt_b_xy - tgt_a_xy
                    denom_p = float(np.linalg.norm(d_sh) * np.linalg.norm(d_tg))
                    cos_contrast = float(np.dot(d_sh, d_tg) / denom_p) if denom_p > 1.0e-9 else 0.0
                    grad_pair_contrast_cos.append(cos_contrast)

            scene_summaries.append(
                {
                    "layout": lay,
                    "title": sc.get("title") or lay,
                    "subtask_a": c0["subtask"],
                    "subtask_b": pair_cap["subtask"] if pair_cap is not None else None,
                    "span_a_str": sc["spans"][int(c0["span_idx"])]["caption_span"],
                    "span_b_str": sc["spans"][int(pair_cap["span_idx"])]["caption_span"] if pair_cap is not None else None,
                    "top_thumb": sc.get("top_thumb"),
                    "board_corners_xy": sc.get("board_corners_xy"),
                    "yellow_corner_xy": sc.get("yellow_corner_xy"),
                    "v_a": float(v_list[0]),
                    "v_b": float(v_list[pair_idx]) if pair_idx is not None else None,
                    "q_slot_a": q_mat[0],
                    "q_slot_b": q_slot_b,
                    "slot_ok": ok,
                    "slot_on_board": on_board,
                    "goals_xy": goals_xy,
                    "brick0_xy": sc["brick0"][:2],
                    "tgt_a_xy": tgt_a_xy,
                    "tgt_b_xy": tgt_b_xy,
                    "raw_am_a_xy": gv[raw_am_a],
                    "raw_am_b_xy": raw_am_b_xy,
                    "raw_err_a_studs": raw_err_a_st,
                    "raw_err_b_studs": raw_err_b_st,
                    "res_err_a_studs": res_err_a_st,
                    "argmax_a_off_board": argmax_a_off_board,
                    "argmax_b_off_board": argmax_b_off_board,
                    "rho_raw": rho_raw_a,
                    "rho_res": rho_res_a,
                    "diag_minus_off": diag_minus_off,
                    "pair_interaction": p_inter,
                    "row_top1": row_top1,
                    "hold_shift_a_xy": sh_true[:2],
                    "hold_shift_b_xy": hold_shift_by_name["pair"][:2] if "pair" in hold_shift_by_name else None,
                    "cos_hold_true": cos_hold_true,
                    "cos_contrast": cos_contrast,
                }
            )
    finally:
        critic.train(was_training)

    metrics = {
        "val_sim_hold/ca_interaction": float(np.mean(ca_interactions)) if ca_interactions else 0.0,
        "val_sim_hold/ca_row_top1": float(np.mean(ca_row_top1)) if ca_row_top1 else 0.0,
        "val_sim_hold/raw_slot_argmax_err_studs": float(np.median(raw_argmax_errs)) if raw_argmax_errs else 0.0,
        "val_sim_hold/resid_slot_argmax_err_studs": float(np.median(resid_argmax_errs)) if resid_argmax_errs else 0.0,
        "val_sim_hold/off_board_argmax_rate": float(np.mean(off_board_argmax_flags)) if off_board_argmax_flags else 0.0,
        "val_sim_hold/slot_spearman_rho": float(np.mean(rhos_true)) if rhos_true else 0.0,
        "val_sim_hold/resid_spearman_rho": float(np.mean(resid_rhos_true)) if resid_rhos_true else 0.0,
        "val_sim_hold/lr_pair_win_rate": float(np.mean([x > 0.0 for x in pair_interactions])) if pair_interactions else 0.0,
        "val_sim_hold/lr_pair_interaction": float(np.mean(pair_interactions)) if pair_interactions else 0.0,
        "val_sim_hold/grad_hold_to_target_cos": float(np.mean(grad_hold_cos)) if grad_hold_cos else 0.0,
        "val_sim_hold/grad_pair_contrast_cos": float(np.mean(grad_pair_contrast_cos)) if grad_pair_contrast_cos else 0.0,
    }

    if out_png is not None and scene_summaries:
        _render_sim_hold_grid_png(scene_summaries, metrics, Path(out_png))
    if out_json is not None:
        p_j = Path(out_json)
        p_j.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            "metrics": metrics,
            "scenes": [
                {
                    "layout": s["layout"],
                    "title": s["title"],
                    "subtask_a": s["subtask_a"],
                    "subtask_b": s["subtask_b"],
                    "v_a": s["v_a"],
                    "v_b": s["v_b"],
                    "raw_err_a_studs": s["raw_err_a_studs"],
                    "raw_err_b_studs": s["raw_err_b_studs"],
                    "argmax_a_off_board": s["argmax_a_off_board"],
                    "argmax_b_off_board": s["argmax_b_off_board"],
                    "pair_interaction": s["pair_interaction"],
                    "diag_minus_off": s["diag_minus_off"],
                    "row_top1": s["row_top1"],
                    "cos_hold_true": s["cos_hold_true"],
                    "cos_contrast": s["cos_contrast"],
                }
                for s in scene_summaries
            ],
        }
        p_j.write_text(json.dumps(serializable, indent=2))

    return metrics


def _draw_board_outline_top_cam(ax: Any, s: dict[str, Any]) -> None:
    """Draw physical 16x8 board boundary + top-right yellow (0,0) L-corner in Top-Camera coordinates (u=Y, v=X_down)."""
    corners = s.get("board_corners_xy")
    if corners is not None:
        # Top-Camera convention: horizontal = +world_Y (right), vertical = +world_X (inverted so robot is at top)
        poly_uv = np.stack([corners[:, 1], corners[:, 0]], axis=1)
        ax.add_patch(
            Polygon(poly_uv, closed=True, fill=False, edgecolor="#111827", lw=2.0, ls="--", zorder=4)
        )
    yc = s.get("yellow_corner_xy")
    if yc is not None and len(yc) > 0:
        ax.scatter(yc[:, 1], yc[:, 0], marker="s", s=26, c="#facc15", edgecolors="#854d0e", linewidths=0.7, zorder=5)


def _style_top_cam_qmap_axes(
    ax: Any,
    g_ok: np.ndarray,
    b0_xy: np.ndarray,
    *,
    show_legend: bool = False,
) -> None:
    all_y = np.concatenate([g_ok[:, 1], [b0_xy[1]]])
    all_x = np.concatenate([g_ok[:, 0], [b0_xy[0]]])
    pad = 0.012
    ax.set_xlim(float(all_y.min()) - pad, float(all_y.max()) + pad)
    # Invert vertical axis so robot (smaller X ≈ 0.275) is at TOP and far board edge (X ≈ 0.43) is at BOTTOM,
    # matching the Top Camera view 1-to-1!
    ax.set_ylim(float(all_x.max()) + pad, float(all_x.min()) - pad)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6.8)
    ax.grid(True, alpha=0.18)
    if show_legend:
        ax.legend(fontsize=6.6, loc="upper left", framealpha=0.92)


def _render_sim_hold_grid_png(scenes: list[dict[str, Any]], metrics: dict[str, float], out_png: Path) -> None:
    """Render 1 row per horizontal scene: [Top Camera Scene | Q(Target A) | Q(Target B) | ΔQ(A - B)] + 6-stud halo."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n = len(scenes)
    fig, axes = plt.subplots(
        n,
        4,
        figsize=(19.0, 3.85 * n),
        squeeze=False,
        gridspec_kw={"width_ratios": [0.92, 1.18, 1.18, 1.18]},
    )

    for row_i, s in enumerate(scenes):
        ok = s["slot_ok"]
        g_all = s["goals_xy"]
        g_unreach = g_all[~ok]
        on_b = s["slot_on_board"][ok]
        g = g_all[ok]
        qa = s["q_slot_a"][ok]
        qb = s["q_slot_b"][ok] if s["q_slot_b"] is not None else qa
        b0 = s["brick0_xy"]

        # Scale square size cleanly so 6-stud halo (~400-500 slots) never overlaps
        n_ok = max(len(g), 1)
        sq_on = 25 if n_ok > 240 else 50
        sq_off = 22 if n_ok > 240 else 44

        # Shared [vmin, vmax] across Target A and Target B on this scene so color shifts are directly comparable
        q_both = np.concatenate([qa, qb])
        vmin_q = float(np.min(q_both))
        vmax_q = float(np.max(q_both))
        if vmax_q - vmin_q < 1.0e-6:
            vmax_q = vmin_q + 1.0e-6

        # Column 0: Top Camera view of the horizontal board with Target A (red) & Target B (cyan)
        ax0 = axes[row_i, 0]
        if s.get("top_thumb") is not None:
            ax0.imshow(s["top_thumb"])
        ax0.axis("off")
        ax0.set_title(
            f"{s['title']}\nA: {s['subtask_a']}\nB: {s['subtask_b'] or 'n/a'}",
            fontsize=7.6,
            loc="left",
        )

        # Column 1: Q(s, Target A, reach -> slot) [on-board squares + 6-stud off-board halo]
        ax1 = axes[row_i, 1]
        if len(g_unreach) > 0:
            ax1.scatter(g_unreach[:, 1], g_unreach[:, 0], s=10, marker="x", c="#d1d5db", linewidths=0.7, alpha=0.65)
        if (~on_b).any():
            ax1.scatter(
                g[~on_b, 1], g[~on_b, 0], c=qa[~on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q,
                s=sq_off, marker="s", alpha=0.90, edgecolors="#9ca3af", linewidths=0.25,
            )
        sc1 = ax1.scatter(
            g[on_b, 1], g[on_b, 0], c=qa[on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q,
            s=sq_on, marker="s",
        )
        _draw_board_outline_top_cam(ax1, s)
        plt.colorbar(sc1, ax=ax1, fraction=0.040, pad=0.02)

        ta = s["tgt_a_xy"]
        am_a = s["raw_am_a_xy"]
        ax1.scatter([ta[1]], [ta[0]], marker="*", s=200, c="#ef4444", edgecolors="black", zorder=7, label="Target A")
        ax1.scatter([am_a[1]], [am_a[0]], marker="X", s=105, c="#f97316", edgecolors="black", zorder=7, label="Q argmax")
        ax1.scatter([b0[1]], [b0[0]], marker="o", s=54, c="white", edgecolors="black", zorder=6, label="Held brick")
        sh_a = s["hold_shift_a_xy"]
        if sh_a is not None and float(np.linalg.norm(sh_a)) > 1.0e-9:
            u_a = sh_a / float(np.linalg.norm(sh_a)) * 0.024
            ax1.quiver(b0[1], b0[0], u_a[1], u_a[0], angles="xy", scale_units="xy", scale=1.0, color="#d946ef", width=0.008, zorder=8)
        off_tag_a = " [OFF-BOARD!]" if s["argmax_a_off_board"] else ""
        ax1.set_title(
            f"Prompt = Target A {s['span_a_str']}\n"
            f"argmax err = {s['raw_err_a_studs']:.1f} studs{off_tag_a} | V = {s['v_a']:+.3f}",
            fontsize=8.0,
        )
        _style_top_cam_qmap_axes(ax1, g_all, b0, show_legend=(row_i == 0))

        # Column 2: Q(s, Target B, reach -> slot) on the EXACT SAME scene & color scale
        ax2 = axes[row_i, 2]
        if len(g_unreach) > 0:
            ax2.scatter(g_unreach[:, 1], g_unreach[:, 0], s=10, marker="x", c="#d1d5db", linewidths=0.7, alpha=0.65)
        if (~on_b).any():
            ax2.scatter(
                g[~on_b, 1], g[~on_b, 0], c=qb[~on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q,
                s=sq_off, marker="s", alpha=0.90, edgecolors="#9ca3af", linewidths=0.25,
            )
        sc2 = ax2.scatter(
            g[on_b, 1], g[on_b, 0], c=qb[on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q,
            s=sq_on, marker="s",
        )
        _draw_board_outline_top_cam(ax2, s)
        plt.colorbar(sc2, ax=ax2, fraction=0.040, pad=0.02)

        tb = s["tgt_b_xy"] if s["tgt_b_xy"] is not None else ta
        am_b = s["raw_am_b_xy"] if s["raw_am_b_xy"] is not None else am_a
        ax2.scatter([tb[1]], [tb[0]], marker="*", s=200, c="#06b6d4", edgecolors="black", zorder=7, label="Target B")
        ax2.scatter([am_b[1]], [am_b[0]], marker="X", s=105, c="#f97316", edgecolors="black", zorder=7, label="Q argmax")
        ax2.scatter([b0[1]], [b0[0]], marker="o", s=54, c="white", edgecolors="black", zorder=6)
        sh_b = s["hold_shift_b_xy"]
        if sh_b is not None and float(np.linalg.norm(sh_b)) > 1.0e-9:
            u_b = sh_b / float(np.linalg.norm(sh_b)) * 0.024
            ax2.quiver(b0[1], b0[0], u_b[1], u_b[0], angles="xy", scale_units="xy", scale=1.0, color="#06b6d4", width=0.008, zorder=8)
        err_b_val = s["raw_err_b_studs"] if s["raw_err_b_studs"] is not None else 0.0
        off_tag_b = " [OFF-BOARD!]" if s["argmax_b_off_board"] else ""
        v_b_val = s["v_b"] if s["v_b"] is not None else s["v_a"]
        ax2.set_title(
            f"Prompt = Target B {s['span_b_str'] or ''}\n"
            f"argmax err = {err_b_val:.1f} studs{off_tag_b} | V = {v_b_val:+.3f}",
            fontsize=8.0,
        )
        _style_top_cam_qmap_axes(ax2, g_all, b0, show_legend=(row_i == 0))

        # Column 3: Difference map ΔQ = Q(Target A) - Q(Target B) (isolates pure target-coordinate sensitivity!)
        ax3 = axes[row_i, 3]
        dq = qa - qb
        dmax = max(float(np.max(np.abs(dq))), 1.0e-4)
        if len(g_unreach) > 0:
            ax3.scatter(g_unreach[:, 1], g_unreach[:, 0], s=10, marker="x", c="#d1d5db", linewidths=0.7, alpha=0.65)
        if (~on_b).any():
            ax3.scatter(
                g[~on_b, 1], g[~on_b, 0], c=dq[~on_b], cmap="RdBu_r", vmin=-dmax, vmax=dmax,
                s=sq_off, marker="s", alpha=0.90, edgecolors="#9ca3af", linewidths=0.25,
            )
        sc3 = ax3.scatter(
            g[on_b, 1], g[on_b, 0], c=dq[on_b], cmap="RdBu_r", vmin=-dmax, vmax=dmax,
            s=sq_on, marker="s",
        )
        _draw_board_outline_top_cam(ax3, s)
        plt.colorbar(sc3, ax=ax3, fraction=0.040, pad=0.02)
        ax3.scatter([ta[1]], [ta[0]], marker="*", s=190, c="#ef4444", edgecolors="black", zorder=7, label="+ΔQ expected (A)")
        ax3.scatter([tb[1]], [tb[0]], marker="*", s=190, c="#06b6d4", edgecolors="black", zorder=7, label="−ΔQ expected (B)")
        p_int = s["pair_interaction"] if s["pair_interaction"] is not None else 0.0
        sw_cos = s["cos_contrast"] if s["cos_contrast"] is not None else 0.0
        ax3.set_title(
            f"Target Shift: Q(A) − Q(B)  (max |ΔQ| = {float(np.max(np.abs(dq))):.4f})\n"
            f"A-vs-B win ΔQ = {p_int:+.4f} | ∇Q steer cos = {sw_cos:+.2f}",
            fontsize=8.0,
        )
        _style_top_cam_qmap_axes(ax3, g_all, b0, show_legend=(row_i == 0))

    fig.suptitle(
        f"Held-Brick Horizontal Board Q-Maps + {OFF_BOARD_MARGIN_STUDS}-Stud Off-Board Halo ({n} scenes, Top-Camera View; dashed box = 16×8 board)\n"
        f"Median argmax err = {metrics['val_sim_hold/raw_slot_argmax_err_studs']:.1f} studs | "
        f"Off-board argmax = {metrics['val_sim_hold/off_board_argmax_rate']*100:.0f}% | "
        f"A-vs-B swap win = {metrics['val_sim_hold/lr_pair_win_rate']*100:.0f}% "
        f"(mean swap ΔQ = {metrics['val_sim_hold/lr_pair_interaction']:+.4f}) | "
        f"∇_a Q swap cos = {metrics['val_sim_hold/grad_pair_contrast_cos']:+.2f}",
        fontsize=10.5,
        y=0.996,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.985])
    fig.savefig(out_png, dpi=125)
    plt.close(fig)
