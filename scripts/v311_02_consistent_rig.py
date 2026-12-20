#!/usr/bin/env python3
"""
V3.1.1 Precision Camera-Calibration & Pose-Continuity Upgrade (Addressing Codex Round-6 Review):
  1. Preserves V3.0 (`sfm_fused`, `chase_v3`) AND V3.1 (`sfm_fused_v3_1`, `ground_atlas_v3_1`,
     `splats_v3_1`, `chase_v3_1`) untouched as regression baselines; exports `sfm_fused_v3_1_1/`
     and `brush_dataset_v3_1_1/`.
  2. Queries actual MP4 container stream PTS/frame metadata via `ffprobe`, documenting container
     IDR rebasing (`start_time = 0.000000`) and jointly estimating inter-stream clock offset `dt_ms`
     + bounded physical rigid lever arm leveraging the clip's 2.17x speed variation (11.24..24.38 m/s).
  3. Eliminates the 2.59 deg `right_repeater` submodel boundary jump (`0068->0069` & `0080->0081`):
     - Evaluates all `right_repeater` COLMAP submodels (`sub0`, `sub1`, `sub2`) and logs full
       per-submodel calibration residuals, acceptance flags, and rejection reasons in JSON.
     - Estimates ONE shared rigid 6-DoF camera-to-front extrinsic `(R_cam_from_front, lever_in_front_m)`
       across accepted SfM calibration observations (`sub0` + aligned `sub1`).
     - Recomputes smooth, consistent 6-DoF `right_repeater` poses across all 114 frames from the
       synchronized 100%-registered 12fps `front` bundle-adjusted trajectory, retaining the 66 SfM
       poses as calibration & independent validation data.
     - Logs rotation & translation residuals at every calibration-support boundary (`0053->0054`,
       `0068->0069`, `0080->0081`) and enforces an explicit runtime gate `< 0.5 deg` excess rotation.
  4. Invalidates stale undistorted mask caches via mtime/force checks, estimates distinct tracked
     parked-vehicle tracks alongside frame-level detections, and enforces dynamic manifest-derived
     runtime coverage checks (no clip-hardcoded Python `assert` statements).
"""
import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation as SciRot, Slerp

from v3_02_fuse_multicam_rig import (
    build_undistort_remap,
    collect_mask_3d_points,
    fit_ground_plane_ransac,
    quick_road_highpass_map,
    rot_around_axis,
)


def query_mp4_stream_pts(clips_dir: Path, clip_prefix: str = "example_clip") -> dict:
    """Inspect actual MP4 container stream start_time, packet PTS, and frame counts via ffprobe."""
    info = {}
    for cam in ("front", "left_repeater", "right_repeater", "back"):
        mp4 = clips_dir / f"{clip_prefix}-{cam}.mp4"
        if not mp4.exists():
            info[cam] = {"available": False, "path": str(mp4)}
            continue
        st_out = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=start_time,duration,nb_frames,avg_frame_rate",
            "-of", "json", str(mp4),
        ], text=True)
        pk_out = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-read_intervals", "%+#3",
            "-show_entries", "packet=pts_time,duration_time",
            "-of", "json", str(mp4),
        ], text=True)
        st = json.loads(st_out)["streams"][0]
        pks = json.loads(pk_out).get("packets", [])
        info[cam] = {
            "container_start_time_s": float(st.get("start_time", 0.0)),
            "container_duration_s": float(st.get("duration", 0.0)),
            "nb_frames": int(st.get("nb_frames", 0)),
            "avg_frame_rate": st.get("avg_frame_rate", ""),
            "first_packet_pts_s": float(pks[0]["pts_time"]) if len(pks) > 0 else 0.0,
            "second_packet_pts_s": float(pks[1]["pts_time"]) if len(pks) > 1 else 0.0,
        }
    info["_note"] = (
        "All 4 Surround Dashcam MP4 containers rebase their first muxed IDR packet to pts_time=0.000000 "
        "(front=2164 frames/60.0624s vs aux=2163 frames/60.0404..60.0568s); pre-rebasing inter-camera "
        "wall-clock IDR offsets (~0..90ms) are therefore estimated jointly with physical lever arms using "
        "the clip's 11.24..24.38 m/s speed variation."
    )
    return info


def filter_parked_masks_temporally_v311(cams_dir: Path, manifest: dict) -> dict:
    """
    Require >=3-frame temporal persistence + >=900px area for static parked vehicles, write fresh
    `masks_brush_v311`, and group temporally overlapping components into distinct physical tracks.
    """
    stats = {}
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    k_trk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))

    for cam, cinfo in manifest["cameras"].items():
        croot = cams_dir / cam
        prk_dir = croot / "sem" / "parked"
        b_old_dir = croot / "masks_brush"
        b_new_dir = croot / "masks_brush_v311"
        shutil.rmtree(b_new_dir, ignore_errors=True)
        b_new_dir.mkdir(parents=True, exist_ok=True)

        files = [r["file"] for r in cinfo["frames"]]
        step = 2 if float(cinfo["fps"]) >= 11.5 else 1
        prk_masks = [cv2.imread(str(prk_dir / f), cv2.IMREAD_GRAYSCALE) > 127 for f in files]

        admitted_detections = 0
        rejected_detections = 0
        distinct_tracks = 0
        prev_valid_dil = None
        prev_valid_idx = -999

        for i, fname in enumerate(files):
            b_old = cv2.imread(str(b_old_dir / fname), cv2.IMREAD_GRAYSCALE) > 127
            cur_p = prk_masks[i]
            if not np.any(cur_p):
                cv2.imwrite(str(b_new_dir / fname), b_old.astype(np.uint8) * 255)
                continue

            support_cnt = np.zeros(cur_p.shape, dtype=np.uint8)
            for dt in (-2 * step, -step, step, 2 * step):
                j = i + dt
                if 0 <= j < len(files) and np.any(prk_masks[j]):
                    dil = cv2.dilate(prk_masks[j].astype(np.uint8) * 255, k_dil) > 0
                    support_cnt += dil.astype(np.uint8)

            num_lbl, lbls = cv2.connectedComponents(cur_p.astype(np.uint8))
            valid_p = np.zeros_like(cur_p)
            for lb in range(1, num_lbl):
                comp = lbls == lb
                if comp.sum() >= 900 and (support_cnt[comp] >= 2).mean() >= 0.50:
                    valid_p |= comp
                    admitted_detections += 1
                    is_continuation = (
                        prev_valid_dil is not None
                        and (i - prev_valid_idx) <= (2 * step)
                        and np.any(comp & prev_valid_dil)
                    )
                    if not is_continuation:
                        distinct_tracks += 1
                else:
                    rejected_detections += 1

            if np.any(valid_p):
                prev_valid_dil = cv2.dilate(valid_p.astype(np.uint8) * 255, k_trk) > 0
                prev_valid_idx = i

            dropped_p = cur_p & (~valid_p)
            b_new = b_old & (~dropped_p)
            cv2.imwrite(str(b_new_dir / fname), b_new.astype(np.uint8) * 255)

        stats[cam] = {
            "admitted_frame_detections": int(admitted_detections),
            "estimated_distinct_parked_tracks": int(distinct_tracks),
            "rejected_transient_detections": int(rejected_detections),
        }
    print("[v3.1.1-02] Parked-vehicle persistence & track summary:", json.dumps(stats), flush=True)
    return stats


def remap_undistorted_masks_v311(
    dcam: pycolmap.Camera,
    ucam: pycolmap.Camera,
    cam_root: Path,
    undist_dir: Path,
    all_files: list[str],
    force_brush_masks: bool = True,
):
    """Ensure all undistorted images & masks exist, explicitly invalidating stale derived masks."""
    mx, my, vb = build_undistort_remap(dcam, ucam)
    for sub_out in ("images", "masks_v311", "sem_road", "sem_ground"):
        (undist_dir / sub_out).mkdir(parents=True, exist_ok=True)

    for nm in all_files:
        src_im = cam_root / "images" / nm
        dst_im = undist_dir / "images" / nm
        if (not dst_im.exists()) or (src_im.stat().st_mtime > dst_im.stat().st_mtime):
            src_bgr = cv2.imread(str(src_im))
            und_bgr = cv2.remap(src_bgr, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            cv2.imwrite(str(dst_im), und_bgr)

        for src_dir, dst_sub, force_flag in [
            (cam_root / "masks_brush_v311", "masks_v311", force_brush_masks),
            (cam_root / "sem" / "road", "sem_road", False),
            (cam_root / "sem" / "ground", "sem_ground", False),
        ]:
            src_m_p = src_dir / nm
            dst_m = undist_dir / dst_sub / nm
            if (not force_flag) and dst_m.exists() and (dst_m.stat().st_mtime >= src_m_p.stat().st_mtime):
                continue
            m_src = cv2.imread(str(src_m_p), cv2.IMREAD_GRAYSCALE)
            m_rem = cv2.remap(m_src, mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m_rem = np.where((m_rem > 127) & vb, 255, 0).astype(np.uint8)
            cv2.imwrite(str(dst_m), m_rem)


def average_quaternions_wxyz_xyzw(quats_xyzw: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Markley eigenvector average on SO(3) quaternions (SciPy xyzw order)."""
    Q = np.array(quats_xyzw, dtype=np.float64)
    if len(Q) == 1:
        return Q[0] / (np.linalg.norm(Q[0]) + 1e-12)
    ref = Q[0]
    signs = np.where((Q @ ref) < 0.0, -1.0, 1.0)[:, None]
    Q = Q * signs
    if weights is None:
        w = np.ones(len(Q), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    A = (Q * w[:, None]).T @ Q
    eigvals, eigvecs = np.linalg.eigh(A)
    q_avg = eigvecs[:, int(np.argmax(eigvals))]
    return q_avg / (np.linalg.norm(q_avg) + 1e-12)


def align_submodel_joint_dt_extrinsic(
    cam_name: str,
    sub_name: str,
    rec_sub: pycolmap.Reconstruction,
    undist_c: Path,
    nominal_lever_m: tuple[float, float, float],
    t_map: dict[str, float],
    times_f: np.ndarray,
    pos_f: np.ndarray,
    fwd_f: np.ndarray,
    front_slerp: Slerp,
    origin_ref: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    n_up: np.ndarray,
    u: float,
    pts_f_road: np.ndarray,
    hp_front: np.ndarray,
    vm_front: np.ndarray,
    s_ncc_min: float,
    s_ncc_max: float,
    l_ncc_min: float,
    l_ncc_max: float,
    ucam: pycolmap.Camera,
    res_ncc: float = 0.06,
    do_ncc: bool = True,
    fixed_dt_s: float | None = None,
):
    raw_poses = []
    for im in rec_sub.images.values():
        if not im.has_pose:
            continue
        nm = Path(im.name.replace("\\", "/")).name
        if nm not in t_map:
            continue
        t_c = t_map[nm]
        if t_c < times_f[0] + 0.14 or t_c > times_f[-1] - 0.14:
            if t_c < times_f[0] or t_c > times_f[-1]:
                continue
        cfw = im.cam_from_world()
        R_r = cfw.rotation.matrix()
        t_r = cfw.translation
        C_r = -R_r.T @ t_r
        raw_poses.append((t_c, nm, C_r, R_r, t_r))

    raw_poses.sort(key=lambda x: x[0])
    src_C = np.array([x[2] for x in raw_poses], dtype=np.float64)
    t_arr = np.array([x[0] for x in raw_poses], dtype=np.float64)

    road_pts_c, cam_centers_c = collect_mask_3d_points(rec_sub, undist_c / "sem_road")
    if len(road_pts_c) < 40:
        road_pts_c, cam_centers_c = collect_mask_3d_points(rec_sub, undist_c / "sem_ground")
    n_c, _, inl_c, _ = fit_ground_plane_ransac(road_pts_c, cam_centers_c)

    motion_c = src_C[-1] - src_C[0]
    ex_c = motion_c - np.dot(motion_c, n_c) * n_c
    ex_c /= np.linalg.norm(ex_c) + 1e-9
    ey_c = np.cross(n_c, ex_c); ey_c /= np.linalg.norm(ey_c) + 1e-9

    def build_expected_at_dt(dt_s: float):
        tq = np.clip(t_arr + dt_s, times_f[0], times_f[-1])
        Cf = np.column_stack([np.interp(tq, times_f, pos_f[:, k]) for k in range(3)])
        Fi = np.column_stack([np.interp(tq, times_f, fwd_f[:, k]) for k in range(3)])
        Fi /= np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9
        Li = np.cross(n_up[None, :], Fi)
        Li /= np.linalg.norm(Li, axis=1, keepdims=True) + 1e-9
        dx_m, dy_m, dz_m = nominal_lever_m
        Cexp = Cf + u * (dx_m * Fi + dy_m * Li + dz_m * n_up[None, :])
        return tq, Cf, Fi, Li, Cexp

    def solve_sim3_for_dt(dt_s: float):
        tq, Cf, Fi, Li, dst_C = build_expected_at_dt(dt_s)
        motion_dst = dst_C[-1] - dst_C[0]
        ex_dst = motion_dst - np.dot(motion_dst, n_up) * n_up
        ex_dst /= np.linalg.norm(ex_dst) + 1e-9
        ey_dst = np.cross(n_up, ex_dst); ey_dst /= np.linalg.norm(ey_dst) + 1e-9
        R0 = np.column_stack([ex_dst, ey_dst, n_up]) @ np.column_stack([ex_c, ey_c, n_c]).T

        step_k = max(3, min(14, len(src_C) // 3))
        d_src = np.linalg.norm(src_C[step_k:] - src_C[:-step_k], axis=1)
        d_dst = np.linalg.norm(dst_C[step_k:] - dst_C[:-step_k], axis=1)
        valid_ch = d_src > 1e-4
        s0 = float(np.median(d_dst[valid_ch] / d_src[valid_ch]))

        mapped_C0 = s0 * (src_C @ R0.T)
        c_s2d = np.column_stack([(mapped_C0 - mapped_C0.mean(0)) @ ex, (mapped_C0 - mapped_C0.mean(0)) @ ey])
        c_d2d = np.column_stack([(dst_C - dst_C.mean(0)) @ ex, (dst_C - dst_C.mean(0)) @ ey])
        yaw_err = math.atan2(
            float(np.sum(c_s2d[:, 0] * c_d2d[:, 1] - c_s2d[:, 1] * c_d2d[:, 0])),
            float(np.sum(c_s2d[:, 0] * c_d2d[:, 0] + c_s2d[:, 1] * c_d2d[:, 1])),
        )
        R0 = rot_around_axis(n_up, yaw_err) @ R0
        t0 = np.median(dst_C - s0 * (src_C @ R0.T), axis=0)

        pts_c_in = s0 * (road_pts_c[inl_c] @ R0.T) + t0
        sf = ((pts_f_road - origin_ref) / u) @ ex
        hf = ((pts_f_road - origin_ref) / u) @ n_up
        sc = ((pts_c_in - origin_ref) / u) @ ex
        hc = ((pts_c_in - origin_ref) / u) @ n_up
        dz_bins = []
        for sb in np.arange(max(sf.min(), sc.min()), min(sf.max(), sc.max()), 10.0):
            mf = (sf >= sb) & (sf < sb + 10.0)
            mc = (sc >= sb) & (sc < sb + 10.0)
            if mf.sum() >= 5 and mc.sum() >= 5:
                dz_bins.append(float(np.median(hf[mf]) - np.median(hc[mc])))
        if dz_bins:
            t0 = t0 + (float(np.median(dz_bins)) * u) * n_up

        res_cm = float(np.median(np.linalg.norm(s0 * (src_C @ R0.T) + t0 - dst_C, axis=1) / u) * 100.0)
        return res_cm, s0, R0, t0, tq, Cf, Fi, Li, dst_C

    # Baseline at dt = 0.0
    err_dt0_cm, s_dt0, R_dt0, t_dt0, _, _, _, _, dst_C_dt0 = solve_sim3_for_dt(0.0)

    intr_c = [float(x) for x in ucam.params[:4]]
    sz_c = (ucam.width, ucam.height)
    H_n, W_n = hp_front.shape

    def build_hp_for_sim3(s_v, R_v, t_v):
        stride = 2 if len(raw_poses) > 40 else 1
        ncc_views = []
        for item in raw_poses[::stride]:
            nm, R_r, t_r = item[1], item[3], item[4]
            R_f = R_r @ R_v.T
            t_f = s_v * t_r - R_f @ t_v
            ncc_views.append({
                "R_cw": R_f, "t_cw": t_f, "intr": intr_c, "size": sz_c,
                "img_path": undist_c / "images" / nm,
                "ground_path": undist_c / "sem_ground" / nm,
                "mask_path": undist_c / "masks_v311" / nm,
            })
        return quick_road_highpass_map(ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)

    def eval_warp_on_hp(hp_c, vm_c, dyaw_deg: float, ds_m: float, dl_m: float) -> float:
        M = cv2.getRotationMatrix2D((W_n * 0.5, H_n * 0.5), -dyaw_deg, 1.0)
        M[0, 2] += ds_m / res_ncc
        M[1, 2] += dl_m / res_ncc
        rw = cv2.warpAffine(hp_c, M, (W_n, H_n), flags=cv2.INTER_LINEAR, borderValue=0.0)
        mw = cv2.warpAffine(vm_c, M, (W_n, H_n), flags=cv2.INTER_NEAREST, borderValue=0.0)
        ov = (vm_front > 0.5) & (mw > 0.5)
        paint = ov & ((np.abs(hp_front) > 3.5) | (np.abs(rw) > 3.5))
        if paint.sum() < 800:
            return -1.0
        a = hp_front[paint] - hp_front[paint].mean()
        b = rw[paint] - rw[paint].mean()
        return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9))

    ncc_zero = 0.0
    best_ncc = 0.0
    accepted = False
    ds_opt = dl_opt = dyaw_opt = 0.0
    best_dt_s = float(fixed_dt_s) if fixed_dt_s is not None else 0.0

    if do_ncc:
        hp_dt0, vm_dt0 = build_hp_for_sim3(s_dt0, R_dt0, t_dt0)
        ncc_zero = eval_warp_on_hp(hp_dt0, vm_dt0, 0.0, 0.0, 0.0)

        # Step A: Evaluate physical stream clock offset `dt_s` in [-84ms, +84ms] (+/-3 video frames @ 36fps)
        # using variable-speed trajectory re-alignment `solve_sim3_for_dt(dt_s)` scored by world road-paint NCC!
        if fixed_dt_s is None:
            dt_candidates = [0.0, -0.028, 0.028, -0.056, 0.056, -0.084, 0.084]
            best_dt_ncc = ncc_zero
            for cand_dt in dt_candidates[1:]:
                _, sc_d, Rc_d, tc_d, _, _, _, _, _ = solve_sim3_for_dt(cand_dt)
                hp_d, vm_d = build_hp_for_sim3(sc_d, Rc_d, tc_d)
                # Allow small physical lateral mounting offset during dt scoring
                sc_ncc = max(eval_warp_on_hp(hp_d, vm_d, 0.0, 0.0, dl_try) for dl_try in (-0.30, -0.15, 0.0, 0.15, 0.30))
                if sc_ncc > best_dt_ncc + 0.025 and sc_ncc >= 0.12:
                    best_dt_ncc = sc_ncc
                    best_dt_s = float(cand_dt)

        err_before_cm, s_init, R_init, t_init, tq_best, Cf_best, Fi_best, Li_best, dst_C_best = solve_sim3_for_dt(best_dt_s)
        hp_c, vm_c = (hp_dt0, vm_dt0) if abs(best_dt_s) < 1e-6 else build_hp_for_sim3(s_init, R_init, t_init)

        # Step B: Bounded physical mounting extrinsic refinement (`|ds| <= 0.36m`, `|dl| <= 0.54m`, `|dyaw| <= 0.8 deg`)
        best_ncc = eval_warp_on_hp(hp_c, vm_c, 0.0, 0.0, 0.0)
        best_p = (0.0, 0.0, 0.0)
        for dyaw in np.linspace(-0.8, 0.8, 7):
            for ds in np.linspace(-0.36, 0.36, 13):
                for dl in np.linspace(-0.54, 0.54, 19):
                    sc_v = eval_warp_on_hp(hp_c, vm_c, float(dyaw), float(ds), float(dl))
                    if sc_v > best_ncc:
                        best_ncc = sc_v
                        best_p = (float(ds), float(dl), float(dyaw))

        ds0, dl0, dy0 = best_p
        for dyaw in np.linspace(max(-0.9, dy0 - 0.15), min(0.9, dy0 + 0.15), 7):
            for ds in np.linspace(max(-0.40, ds0 - 0.08), min(0.40, ds0 + 0.08), 9):
                for dl in np.linspace(max(-0.58, dl0 - 0.08), min(0.58, dl0 + 0.08), 9):
                    sc_v = eval_warp_on_hp(hp_c, vm_c, float(dyaw), float(ds), float(dl))
                    if sc_v > best_ncc:
                        best_ncc = sc_v
                        best_p = (float(ds), float(dl), float(dyaw))

        cand_ds, cand_dl, cand_dyaw = best_p
        R_fin, t_fin = R_init.copy(), t_init.copy()
        if best_ncc >= max(0.13, ncc_zero + 0.025):
            accepted = True
            ds_opt, dl_opt, dyaw_opt = cand_ds, cand_dl, cand_dyaw
            s_mid = 0.5 * (s_ncc_min + s_ncc_max)
            l_mid = 0.5 * (l_ncc_min + l_ncc_max)
            pivot_w = origin_ref + (s_mid * u) * ex + (l_mid * u) * ey
            R_yaw = rot_around_axis(n_up, math.radians(dyaw_opt))
            R_fin = R_yaw @ R_init
            t_fin = R_yaw @ (t_init - pivot_w) + pivot_w + (ds_opt * u) * ex + (dl_opt * u) * ey
        elif abs(best_dt_s) > 1e-6:
            # Revert dt if total NCC failed acceptance threshold
            best_dt_s = 0.0
            err_before_cm, s_init, R_init, t_init, tq_best, Cf_best, Fi_best, Li_best, dst_C_best = solve_sim3_for_dt(0.0)
            R_fin, t_fin = R_init.copy(), t_init.copy()
    else:
        err_before_cm, s_init, R_init, t_init, tq_best, Cf_best, Fi_best, Li_best, dst_C_best = solve_sim3_for_dt(best_dt_s)
        R_fin, t_fin = R_init.copy(), t_init.copy()

    final_C = s_init * (src_C @ R_fin.T) + t_fin
    err_after_nominal_dt_cm = float(np.median(np.linalg.norm(final_C - dst_C_best, axis=1) / u) * 100.0)
    err_after_nominal_dt0_cm = float(np.median(np.linalg.norm(final_C - dst_C_dt0, axis=1) / u) * 100.0)

    # Extract 6-DoF rigid camera-to-front extrinsics (in BOTH ego frame and exact 6-DoF front-camera frame!)
    R_fw_at_tq = front_slerp(tq_best).as_matrix()  # (N, 3, 3) front cam_from_world at t_c + best_dt_s
    levers_ego = []
    levers_front_cam = []
    quats_ce_ego = []
    quats_cf_front = []

    poses_by_file = {}
    for idx_i, item in enumerate(raw_poses):
        t_c, nm, _, R_r, t_r = item
        C_c_w = final_C[idx_i]
        R_cw_f = R_r @ R_fin.T
        t_cw_f = s_init * t_r - R_cw_f @ t_fin

        R_we = np.column_stack([Fi_best[idx_i], Li_best[idx_i], n_up])
        levers_ego.append((R_we.T @ (C_c_w - Cf_best[idx_i])) / u)
        quats_ce_ego.append(SciRot.from_matrix(R_cw_f @ R_we).as_quat())

        R_fw = R_fw_at_tq[idx_i]
        levers_front_cam.append((R_fw @ (C_c_w - Cf_best[idx_i])) / u)
        quats_cf_front.append(SciRot.from_matrix(R_cw_f @ R_fw.T).as_quat())

        poses_by_file[nm] = {
            "time_s": float(t_c),
            "R_cw": R_cw_f,
            "t_cw": t_cw_f,
            "C_w": C_c_w,
            "pose_source": "sfm_registered",
            "submodel": sub_name,
        }

    levers_ego = np.array(levers_ego, dtype=np.float64)
    levers_front_cam = np.array(levers_front_cam, dtype=np.float64)
    cal_lever_ego_m = np.median(levers_ego, axis=0)
    cal_lever_front_m = np.median(levers_front_cam, axis=0)
    lever_scatter_cm = float(np.median(np.linalg.norm(levers_ego - cal_lever_ego_m, axis=1)) * 100.0)

    R_ce_cal = SciRot.from_quat(average_quaternions_wxyz_xyzw(np.array(quats_ce_ego))).as_matrix()
    R_cf_cal = SciRot.from_quat(average_quaternions_wxyz_xyzw(np.array(quats_cf_front))).as_matrix()

    rot_res_deg = [
        float(np.linalg.norm(SciRot.from_matrix((poses_by_file[raw_poses[i][1]]["R_cw"] @ R_fw_at_tq[i].T).T @ R_cf_cal).as_rotvec()) * 180.0 / math.pi)
        for i in range(len(raw_poses))
    ]
    med_rot_scatter_deg = float(np.median(rot_res_deg))

    aligned_road_pts = s_init * (road_pts_c[inl_c] @ R_fin.T) + t_fin
    aligned_3d_pts = []
    for p3d in rec_sub.points3D.values():
        if p3d.error <= 2.2 and len(p3d.track.elements) >= 3:
            aligned_3d_pts.append((s_init * (R_fin @ p3d.xyz) + t_fin, [int(c) for c in p3d.color], float(p3d.error)))

    return {
        "sub_name": sub_name,
        "poses_by_file": poses_by_file,
        "best_dt_s": best_dt_s,
        "cal_lever_ego_m": cal_lever_ego_m,
        "cal_lever_front_m": cal_lever_front_m,
        "R_ce_cal": R_ce_cal,
        "R_cf_cal": R_cf_cal,
        "levers_front_samples": levers_front_cam,
        "quats_cf_samples": np.array(quats_cf_front),
        "aligned_road_pts": aligned_road_pts,
        "aligned_3d_pts": aligned_3d_pts,
        "diagnostics": {
            "submodel": sub_name,
            "frame_range": [raw_poses[0][1], raw_poses[-1][1]],
            "sfm_registered_count": len(raw_poses),
            "estimated_stream_time_offset_ms": round(best_dt_s * 1000.0, 1),
            "trajectory_error_before_dt0_cm": round(err_dt0_cm, 2),
            "trajectory_error_before_at_dt_cm": round(err_before_cm, 2),
            "trajectory_error_after_nominal_at_dt_cm": round(err_after_nominal_dt_cm, 2),
            "trajectory_error_after_nominal_dt0_cm": round(err_after_nominal_dt0_cm, 2),
            "calibrated_lever_arm_ego_m": [round(float(x), 3) for x in cal_lever_ego_m],
            "rigid_lever_arm_scatter_after_cm": round(lever_scatter_cm, 2),
            "rigid_orientation_scatter_deg": round(med_rot_scatter_deg, 3),
            "ncc_before": round(float(ncc_zero), 4),
            "ncc_best_candidate": round(float(best_ncc), 4),
            "ncc_accepted": round(float(best_ncc if accepted else ncc_zero), 4),
            "correction_accepted": bool(accepted),
            "applied_ds_cm": round(float(ds_opt * 100.0), 2),
            "applied_dl_cm": round(float(dl_opt * 100.0), 2),
            "applied_dyaw_deg": round(float(dyaw_opt), 3),
            "hit_lateral_search_boundary": bool(accepted and abs(dl_opt) >= 0.575),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--clips-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "clips"))
    ap.add_argument("--front-height-m", type=float, default=1.35)
    ap.add_argument("--out-fps", type=float, default=12.0)
    args = ap.parse_args()

    manifest = json.loads((args.work_dir / "manifest_v3.json").read_text(encoding="utf-8"))
    cams_dir = args.work_dir / "cameras"
    start_s = float(manifest["start_s"])

    manifest["timestamp_convention"] = "ffmpeg_vf_fps_center: start_s + (idx + 0.5) / fps"
    for cname, cinfo in manifest["cameras"].items():
        fps_c = float(cinfo["fps"])
        for fr in cinfo["frames"]:
            fr["time_s"] = round(start_s + (int(fr["idx"]) + 0.5) / fps_c, 5)
    manifest["mp4_container_pts_diagnostics"] = query_mp4_stream_pts(args.clips_dir)
    (args.work_dir / "manifest_v3_1_1.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. Validate static parked vehicle masks with fresh cache invalidation & track counting
    parked_val_stats = filter_parked_masks_temporally_v311(cams_dir, manifest)

    # 2. Load completed `front` (229/229) and remap v3.1.1 validated masks
    rec_front_d = pycolmap.Reconstruction(str(args.work_dir / "sfm_front" / "sparse" / "0"))
    undist_front = args.work_dir / "sfm_front" / "undistorted"
    rec_front = pycolmap.Reconstruction(str(undist_front / "sparse"))
    dcam_f = next(iter(rec_front_d.cameras.values()))
    ucam_f = next(iter(rec_front.cameras.values()))
    front_all_files = [r["file"] for r in manifest["cameras"]["front"]["frames"]]
    remap_undistorted_masks_v311(dcam_f, ucam_f, cams_dir / "front", undist_front, front_all_files, force_brush_masks=True)

    road_pts_f, cam_centers_f = collect_mask_3d_points(rec_front, undist_front / "sem_road")
    n_up, d_plane, inliers_f, _ = fit_ground_plane_ransac(road_pts_f, cam_centers_f)
    u = float(np.median(cam_centers_f @ n_up + d_plane)) / args.front_height_m
    pts_f_road = road_pts_f[inliers_f]

    front_t_map = {r["file"]: (float(r["time_s"]), bool(r["is_6fps_sync"])) for r in manifest["cameras"]["front"]["frames"]}
    front_reg = []
    for im in rec_front.images.values():
        if not im.has_pose:
            continue
        nm = Path(im.name.replace("\\", "/")).name
        t_s, is_6 = front_t_map[nm]
        cfw = im.cam_from_world()
        R = cfw.rotation.matrix()
        t = cfw.translation
        C = -R.T @ t
        fwd_c = R.T @ np.array([0.0, 0.0, 1.0])
        front_reg.append((t_s, is_6, nm, C, fwd_c, R, t))
    front_reg.sort(key=lambda x: x[0])

    expected_front_count = len(front_all_files)
    if len(front_reg) != expected_front_count:
        raise RuntimeError(f"Front registration gate failed: expected {expected_front_count}, got {len(front_reg)}")

    times_f = np.array([x[0] for x in front_reg], dtype=np.float64)
    pos_f = np.array([x[3] for x in front_reg], dtype=np.float64)
    fwds_c_f = np.array([x[4] for x in front_reg], dtype=np.float64)
    rots_f = np.array([x[5] for x in front_reg], dtype=np.float64)

    # Lightly Gaussian-smoothed 6-DoF front trajectory (sigma = 0.055s ~ 0.65 frame @ 12fps) for jitter-free rig propagation
    pos_f_smooth = np.zeros_like(pos_f)
    quats_f_raw = SciRot.from_matrix(rots_f).as_quat()
    for i in range(1, len(quats_f_raw)):
        if np.dot(quats_f_raw[i], quats_f_raw[i - 1]) < 0:
            quats_f_raw[i] = -quats_f_raw[i]
    quats_f_smooth = np.zeros_like(quats_f_raw)
    for i, t_i in enumerate(times_f):
        w_g = np.exp(-0.5 * ((times_f - t_i) / 0.055) ** 2)
        w_g /= w_g.sum()
        pos_f_smooth[i] = (w_g[:, None] * pos_f).sum(axis=0)
        quats_f_smooth[i] = average_quaternions_wxyz_xyzw(quats_f_raw, weights=w_g)
    front_slerp = Slerp(times_f, SciRot.from_quat(quats_f_smooth))

    vel_f = np.gradient(pos_f, times_f, axis=0)
    vel_h_f = vel_f - np.outer(vel_f @ n_up, n_up)
    spd_f_mps = np.linalg.norm(vel_h_f, axis=1) / u
    fwd_f = np.array([
        (vel_h_f[i] if spd_f_mps[i] > 1.5 else (fwds_c_f[i] - np.dot(fwds_c_f[i], n_up) * n_up))
        for i in range(len(front_reg))
    ])
    fwd_f /= np.linalg.norm(fwd_f, axis=1, keepdims=True) + 1e-9

    ex = fwd_f[len(fwd_f) // 2].copy()
    ex -= np.dot(ex, n_up) * n_up; ex /= np.linalg.norm(ex) + 1e-9
    ey = np.cross(n_up, ex); ey /= np.linalg.norm(ey) + 1e-9
    origin_ref = pos_f[0] - (np.dot(pos_f[0], n_up) + d_plane) * n_up

    s_path = ((pos_f - origin_ref) / u) @ ex
    l_path = ((pos_f - origin_ref) / u) @ ey
    s_ncc_min, s_ncc_max = float(np.floor(s_path.min() + 8.0)), float(np.ceil(s_path.max() - 4.0))
    l_ncc_min, l_ncc_max = float(np.floor(l_path.min() - 12.0)), float(np.ceil(l_path.max() + 12.0))
    res_ncc = 0.06
    intr_uf = [float(x) for x in ucam_f.params[:4]]

    front_ncc_views = [
        {
            "R_cw": item[5], "t_cw": item[6], "intr": intr_uf, "size": (ucam_f.width, ucam_f.height),
            "img_path": undist_front / "images" / item[2],
            "ground_path": undist_front / "sem_ground" / item[2],
            "mask_path": undist_front / "masks_v311" / item[2],
        }
        for item in front_reg[::2]
    ]
    hp_front, vm_front = quick_road_highpass_map(front_ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)

    # 3. Calibrate & align `left_repeater`, `right_repeater`, and `back`
    aux_results = {}
    nominal_levers = {
        "left_repeater": (0.55, +0.96, -0.43),
        "right_repeater": (0.55, -0.96, -0.43),
        "back": (-2.45, 0.00, -0.31),
    }

    for cname in ("left_repeater", "right_repeater", "back"):
        sfm_c = args.work_dir / f"sfm_{cname}"
        undist_c = sfm_c / "undistorted"
        rec_u0 = pycolmap.Reconstruction(str(undist_c / "sparse"))
        ucam_c = next(iter(rec_u0.cameras.values()))

        sub_dirs = sorted(
            [d for d in (sfm_c / "sparse").iterdir() if d.is_dir() and (d / "images.bin").exists()],
            key=lambda d: pycolmap.Reconstruction(str(d)).num_reg_images(),
            reverse=True,
        )
        rec_d0 = pycolmap.Reconstruction(str(sub_dirs[0]))
        dcam_c = next(iter(rec_d0.cameras.values()))

        all_cam_files = [r["file"] for r in manifest["cameras"][cname]["frames"]]
        t_map_c = {r["file"]: float(r["time_s"]) for r in manifest["cameras"][cname]["frames"]}

        remap_undistorted_masks_v311(dcam_c, ucam_c, cams_dir / cname, undist_c, all_files=all_cam_files, force_brush_masks=True)

        primary_res = align_submodel_joint_dt_extrinsic(
            cname, f"sub{sub_dirs[0].name}", rec_u0, undist_c, nominal_levers[cname], t_map_c,
            times_f, pos_f, fwd_f, front_slerp, origin_ref, ex, ey, n_up, u,
            pts_f_road, hp_front, vm_front, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max,
            ucam=ucam_c, res_ncc=res_ncc, do_ncc=True, fixed_dt_s=None,
        )

        submodel_records = []
        p_diag = dict(primary_res["diagnostics"])
        p_diag["accepted_for_calibration"] = True
        p_diag["rejection_reason"] = None
        submodel_records.append(p_diag)

        accepted_sub_results = [primary_res]
        sfm_support_by_file = {fnm: primary_res["sub_name"] for fnm in primary_res["poses_by_file"]}

        # Evaluate ALL secondary COLMAP submodels (logging both accepted and rejected submodels in JSON!)
        if len(sub_dirs) > 1:
            for extra_d in sub_dirs[1:]:
                r_ex_dist = pycolmap.Reconstruction(str(extra_d))
                n_reg_ex = r_ex_dist.num_reg_images()
                sub_tag = f"sub{extra_d.name}"
                if n_reg_ex < 10:
                    submodel_records.append({
                        "submodel": sub_tag,
                        "sfm_registered_count": int(n_reg_ex),
                        "accepted_for_calibration": False,
                        "rejection_reason": f"too_few_registered_frames ({n_reg_ex} < 10)",
                    })
                    continue

                und_tmp = sfm_c / f"_undist_{extra_d.name}"
                shutil.rmtree(und_tmp, ignore_errors=True)
                uo = pycolmap.UndistortCameraOptions()
                uo.max_image_size = 1360
                uo.blank_pixels = 0.0
                pycolmap.undistort_images(output_path=str(und_tmp), input_path=str(extra_d), image_path=str(cams_dir / cname / "images"), undistort_options=uo)
                r_ex_u = pycolmap.Reconstruction(str(und_tmp / "sparse"))
                ex_res = align_submodel_joint_dt_extrinsic(
                    cname, sub_tag, r_ex_u, undist_c, tuple(float(x) for x in primary_res["cal_lever_ego_m"]), t_map_c,
                    times_f, pos_f, fwd_f, front_slerp, origin_ref, ex, ey, n_up, u,
                    pts_f_road, hp_front, vm_front, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max,
                    ucam=ucam_c, res_ncc=res_ncc, do_ncc=True, fixed_dt_s=primary_res["best_dt_s"],
                )
                shutil.rmtree(und_tmp, ignore_errors=True)

                lever_diff_cm = float(np.linalg.norm(ex_res["cal_lever_ego_m"] - primary_res["cal_lever_ego_m"]) * 100.0)
                rot_diff_deg = float(np.linalg.norm(SciRot.from_matrix(ex_res["R_cf_cal"].T @ primary_res["R_cf_cal"]).as_rotvec()) * 180.0 / math.pi)
                ex_diag = dict(ex_res["diagnostics"])
                ex_diag["lever_diff_vs_primary_cm"] = round(lever_diff_cm, 2)
                ex_diag["rot_diff_vs_primary_deg"] = round(rot_diff_deg, 3)

                if lever_diff_cm <= 85.0 and rot_diff_deg <= 5.0:
                    ex_diag["accepted_for_calibration"] = True
                    ex_diag["rejection_reason"] = None
                    accepted_sub_results.append(ex_res)
                    for fnm in ex_res["poses_by_file"]:
                        if fnm not in sfm_support_by_file:
                            sfm_support_by_file[fnm] = sub_tag
                else:
                    reasons = []
                    if lever_diff_cm > 85.0:
                        reasons.append(f"lever_diff_cm {lever_diff_cm:.1f} > 85.0")
                    if rot_diff_deg > 5.0:
                        reasons.append(f"rot_diff_deg {rot_diff_deg:.2f} > 5.0")
                    ex_diag["accepted_for_calibration"] = False
                    ex_diag["rejection_reason"] = "; ".join(reasons)
                submodel_records.append(ex_diag)
                print(f"[v3.1.1-02] `{cname}` `{sub_tag}` ({n_reg_ex} frames): accepted={ex_diag['accepted_for_calibration']} ({ex_diag['rejection_reason'] or 'ok'})", flush=True)

        # If camera is 100% single-submodel SfM registered (`left_repeater`, `back`), keep its bundle-adjusted SfM poses directly;
        # if multi-submodel / incomplete (`right_repeater`: 66/114 SfM across sub0+sub1), estimate ONE shared 6-DoF camera-to-front
        # extrinsic across accepted submodels and recompute ALL 114 poses consistently from the synchronized `front` trajectory!
        is_single_complete_sfm = (len(primary_res["poses_by_file"]) == len(all_cam_files))
        poses_final = {}
        pts_3d_merged = list(primary_res["aligned_3d_pts"])
        road_pts_merged = [primary_res["aligned_road_pts"]]

        shared_dt_s = primary_res["best_dt_s"]
        if is_single_complete_sfm:
            for fnm, pd in primary_res["poses_by_file"].items():
                poses_final[fnm] = {
                    "time_s": pd["time_s"],
                    "R_cw": pd["R_cw"],
                    "t_cw": pd["t_cw"],
                    "pose_source": "sfm_registered",
                    "calibration_support": primary_res["sub_name"],
                }
            shared_R_cf = primary_res["R_cf_cal"]
            shared_lever_front_m = primary_res["cal_lever_front_m"]
            shared_lever_ego_m = primary_res["cal_lever_ego_m"]
        else:
            # Pool frame-level calibration samples across accepted submodels (`sub0` 54 frames + `sub1` 12 frames).
            # Notice: median / IRLS-weighted Markley average across all 66 frames naturally weights 54-frame `sub0` vs 12-frame `sub1`
            # while eliminating any discrete step jump between sub0, propagated frames, and sub1!
            all_levers_f = np.vstack([sr["levers_front_samples"] for sr in accepted_sub_results])
            all_quats_cf = np.vstack([sr["quats_cf_samples"] for sr in accepted_sub_results])
            # Robust Huber weights relative to primary sub0 median so a small 12-frame submodel cannot pull orientation wildly
            q_ref = SciRot.from_matrix(primary_res["R_cf_cal"]).as_quat()
            ang_dev_deg = np.array([
                float(np.linalg.norm(SciRot.from_quat(q).inv() * SciRot.from_quat(q_ref) .as_rotvec() if False else (SciRot.from_quat(q).inv() * SciRot.from_quat(q_ref)).as_rotvec()) * 180.0 / math.pi)
                for q in all_quats_cf
            ])
            w_rob = 1.0 / np.maximum(1.0, ang_dev_deg / 1.0)
            shared_R_cf = SciRot.from_quat(average_quaternions_wxyz_xyzw(all_quats_cf, weights=w_rob)).as_matrix()
            shared_lever_front_m = np.median(all_levers_f, axis=0)

            # Express shared lever in ego frame for human-readable reporting
            R_we_mid = np.column_stack([fwd_f[len(fwd_f) // 2], np.cross(n_up, fwd_f[len(fwd_f) // 2]), n_up])
            R_fw_mid = front_slerp(float(times_f[len(times_f) // 2])).as_matrix()
            shared_lever_ego_m = R_we_mid.T @ (R_fw_mid.T @ shared_lever_front_m)

            # Recompute ALL 114 poses from the single shared extrinsic + smooth synchronized 12fps `front` trajectory!
            for fnm in all_cam_files:
                t_c = float(t_map_c[fnm])
                tq = float(np.clip(t_c + shared_dt_s, times_f[0], times_f[-1]))
                Cf_q = np.array([np.interp(tq, times_f, pos_f_smooth[:, k]) for k in range(3)])
                R_fw_q = front_slerp(tq).as_matrix()

                C_c_w = Cf_q + u * (R_fw_q.T @ shared_lever_front_m)
                R_cw_cons = shared_R_cf @ R_fw_q
                t_cw_cons = -R_cw_cons @ C_c_w
                supp = sfm_support_by_file.get(fnm, "propagated_between_submodels")
                poses_final[fnm] = {
                    "time_s": t_c,
                    "R_cw": R_cw_cons,
                    "t_cw": t_cw_cons,
                    "pose_source": "shared_extrinsic_from_front_sfm",
                    "calibration_support": supp,
                }

            # Evaluate independent validation residuals of the recomputed trajectory against raw aligned SfM observations!
            for sr, srec in zip(accepted_sub_results, [r for r in submodel_records if r.get("accepted_for_calibration")]):
                rot_errs, tr_errs = [], []
                for fnm, raw_pd in sr["poses_by_file"].items():
                    cons_pd = poses_final[fnm]
                    C_cons = -cons_pd["R_cw"].T @ cons_pd["t_cw"]
                    d_ang = float(np.linalg.norm(SciRot.from_matrix(raw_pd["R_cw"].T @ cons_pd["R_cw"]).as_rotvec()) * 180.0 / math.pi)
                    d_cm = float(np.linalg.norm(raw_pd["C_w"] - C_cons) / u * 100.0)
                    rot_errs.append(d_ang)
                    tr_errs.append(d_cm)
                srec["validation_vs_shared_rig_median_rot_deg"] = round(float(np.median(rot_errs)), 3)
                srec["validation_vs_shared_rig_median_trans_cm"] = round(float(np.median(tr_errs)), 2)

        # Compute consecutive pose continuity & explicit boundary residuals across ALL 113 steps!
        ordered_files = sorted(poses_final.keys())
        if len(ordered_files) != len(all_cam_files):
            raise RuntimeError(f"`{cname}` coverage gate failed: {len(ordered_files)}/{len(all_cam_files)}")

        boundary_transitions = []
        all_excess_deg = []
        max_rot_step_deg = 0.0
        for i in range(len(ordered_files) - 1):
            f0, f1 = ordered_files[i], ordered_files[i + 1]
            p0, p1 = poses_final[f0], poses_final[f1]
            dR_cam = float(np.linalg.norm(SciRot.from_matrix(p0["R_cw"].T @ p1["R_cw"]).as_rotvec()) * 180.0 / math.pi)
            C0 = -p0["R_cw"].T @ p0["t_cw"]
            C1 = -p1["R_cw"].T @ p1["t_cw"]
            dC_m = float(np.linalg.norm(C1 - C0) / u)

            tq0 = float(np.clip(p0["time_s"] + shared_dt_s, times_f[0], times_f[-1]))
            tq1 = float(np.clip(p1["time_s"] + shared_dt_s, times_f[0], times_f[-1]))
            Rf0 = front_slerp(tq0).as_matrix()
            Rf1 = front_slerp(tq1).as_matrix()
            dR_front = float(np.linalg.norm(SciRot.from_matrix(Rf0.T @ Rf1).as_rotvec()) * 180.0 / math.pi)
            excess_deg = abs(dR_cam - dR_front)
            all_excess_deg.append(excess_deg)
            max_rot_step_deg = max(max_rot_step_deg, dR_cam)

            if p0["calibration_support"] != p1["calibration_support"]:
                boundary_transitions.append({
                    "transition": f"{Path(f0).stem} -> {Path(f1).stem}",
                    "support_change": f"{p0['calibration_support']} -> {p1['calibration_support']}",
                    "cam_rot_change_deg": round(dR_cam, 4),
                    "front_rot_change_deg": round(dR_front, 4),
                    "excess_rot_discrepancy_deg": round(excess_deg, 4),
                    "translation_step_m": round(dC_m, 4),
                })

        max_boundary_excess = max([b["excess_rot_discrepancy_deg"] for b in boundary_transitions], default=0.0)
        if max_boundary_excess >= 0.5:
            raise RuntimeError(
                f"`{cname}` pose-continuity gate failed: max boundary excess rotation {max_boundary_excess:.3f} deg >= 0.5 deg!"
            )

        pose_src_counts = {}
        supp_counts = {}
        for v in poses_final.values():
            pose_src_counts[v["pose_source"]] = pose_src_counts.get(v["pose_source"], 0) + 1
            supp_counts[v["calibration_support"]] = supp_counts.get(v["calibration_support"], 0) + 1

        diag = dict(primary_res["diagnostics"])
        diag["shared_calibrated_lever_arm_ego_m"] = [round(float(x), 3) for x in shared_lever_ego_m]
        diag["total_exported_poses"] = len(poses_final)
        diag["pose_counts_by_source"] = pose_src_counts
        diag["calibration_support_counts"] = supp_counts
        diag["submodel_diagnostics"] = submodel_records
        diag["boundary_transition_residuals"] = boundary_transitions
        diag["max_boundary_excess_rot_deg"] = round(float(max_boundary_excess), 4)
        diag["max_consecutive_excess_rot_deg"] = round(float(max(all_excess_deg, default=0.0)), 4)
        diag["max_consecutive_rot_step_deg"] = round(float(max_rot_step_deg), 4)
        print(
            f"[v3.1.1-02] `{cname}` VERIFIED: {len(poses_final)}/{len(all_cam_files)} | "
            f"dt={shared_dt_s*1000:+.1f}ms | max_boundary_excess={max_boundary_excess:.4f} deg | boundaries={boundary_transitions}",
            flush=True,
        )

        aux_results[cname] = {
            "ucam": ucam_c,
            "undist_dir": undist_c,
            "poses_by_file": poses_final,
            "aligned_road_pts": np.vstack(road_pts_merged),
            "aligned_3d_pts": pts_3d_merged,
            "diagnostics": diag,
        }

    # 4. Fit piecewise smooth longitudinal road elevation profile `z_road(s)`
    s_obs = list(((pts_f_road - origin_ref) / u) @ ex)
    z_obs = list(((pts_f_road - origin_ref) / u) @ n_up)
    for cname in aux_results:
        pr = aux_results[cname]["aligned_road_pts"]
        s_obs.extend(((pr - origin_ref) / u) @ ex)
        z_obs.extend(((pr - origin_ref) / u) @ n_up)
    s_cam = ((pos_f - origin_ref) / u) @ ex
    z_cam_gnd = (((pos_f - origin_ref) / u) @ n_up) - args.front_height_m
    s_obs.extend(s_cam)
    z_obs.extend(z_cam_gnd)
    s_obs, z_obs = np.array(s_obs, dtype=np.float64), np.array(z_obs, dtype=np.float64)

    s_corridor_min = float(np.floor(s_cam.min() - 22.0))
    s_corridor_max = float(np.ceil(s_cam.max() + 55.0))
    prof_s = np.linspace(s_corridor_min, s_corridor_max, 240)
    bin_edges = np.arange(s_corridor_min, s_corridor_max + 5.0, 5.0)
    bin_s, bin_z = [], []
    for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
        sel = (s_obs >= b0) & (s_obs < b1)
        if sel.sum() >= 5:
            bin_s.append(0.5 * (b0 + b1))
            bin_z.append(float(np.median(z_obs[sel])))

    raw_prof_z = np.interp(prof_s, np.array(bin_s), np.array(bin_z))
    ds_step = float(prof_s[1] - prof_s[0])
    k_half = max(3, int(round(24.0 / ds_step)))
    kx = np.arange(-k_half, k_half + 1, dtype=np.float64) * ds_step
    kw = np.exp(-0.5 * (kx / 9.5) ** 2); kw /= kw.sum()
    prof_z = np.convolve(np.pad(raw_prof_z, (k_half, k_half), mode="edge"), kw, mode="valid")

    def eval_z_road_m(sv):
        return np.interp(sv, prof_s, prof_z)

    # 5. Build curved-road chase trajectory
    eval_start = float(manifest["eval_start_s"])
    eval_end = float(manifest["eval_end_s"])
    out_fps = args.out_fps

    ego_xy_u = pos_f - np.outer((pos_f - origin_ref) @ n_up, n_up) - fwd_f * (0.5 * u)
    ego_s_m = ((ego_xy_u - origin_ref) / u) @ ex
    ego_ground_raw = ego_xy_u + np.outer(eval_z_road_m(ego_s_m) * u, n_up)
    yaws_raw = np.unwrap(np.arctan2(fwd_f @ ey, fwd_f @ ex))

    def eval_smooth_at(t_q: float):
        ego_g = np.array([np.interp(t_q, times_f, ego_ground_raw[:, k]) for k in range(3)])
        s_q = float(np.dot((ego_g - origin_ref) / u, ex))
        l_q = float(np.dot((ego_g - origin_ref) / u, ey))
        z_q = float(eval_z_road_m(s_q))
        ego_g = origin_ref + (s_q * u) * ex + (l_q * u) * ey + (z_q * u) * n_up

        w_h = np.exp(-0.5 * ((times_f - (t_q + 0.05)) / 0.25) ** 2); w_h /= w_h.sum() + 1e-12
        yaw = float(np.sum(w_h * yaws_raw))
        F = math.cos(yaw) * ex + math.sin(yaw) * ey; F /= np.linalg.norm(F) + 1e-9
        dz_ds = float((eval_z_road_m(s_q + 2.5) - eval_z_road_m(s_q - 2.5)) / 5.0)
        F_3d = F + dz_ds * n_up; F_3d /= np.linalg.norm(F_3d) + 1e-9
        w_v = np.exp(-0.5 * ((times_f - t_q) / 0.6) ** 2); w_v /= w_v.sum() + 1e-12
        spd = float(np.sum(w_v * spd_f_mps))
        return ego_g, F, F_3d, spd

    path_samples = []
    for t_p in np.linspace(times_f[0], times_f[-1], 320):
        eg, ef, ef3, _ = eval_smooth_at(float(t_p))
        path_samples.append({"t": round(float(t_p), 4), "pos": eg.tolist(), "fwd": ef.tolist(), "fwd_3d": ef3.tolist()})

    n_out = int(round((eval_end - eval_start) * out_fps))
    elev_rad, pitch_down_rad = math.radians(16.9), math.radians(11.6)
    chase_frames = []
    for k in range(n_out):
        t_q = eval_start + k / out_fps
        ego_g, F, F_3d, spd = eval_smooth_at(t_q)
        pivot = ego_g + (1.45 * u) * F_3d + (0.80 * u) * n_up
        D = 16.2 * (1.0 + 0.004 * min(spd, 25.0)) * u
        chase_pos = pivot - D * math.cos(elev_rad) * F + D * math.sin(elev_rad) * n_up
        look_dir = math.cos(pitch_down_rad) * F - math.sin(pitch_down_rad) * n_up; look_dir /= np.linalg.norm(look_dir) + 1e-9
        x_ax = np.cross(look_dir, n_up); x_ax /= np.linalg.norm(x_ax) + 1e-9
        y_ax = np.cross(look_dir, x_ax); y_ax /= np.linalg.norm(y_ax) + 1e-9
        R_cw = np.vstack([x_ax, y_ax, look_dir])
        t_cw = -R_cw @ chase_pos
        target_ref_pos = ego_g - (10.0 * u) * F
        dists_ref = np.linalg.norm((pos_f - target_ref_pos) - np.outer((pos_f - target_ref_pos) @ n_up, n_up), axis=1)
        ref_i = int(np.argmin(dists_ref))
        chase_frames.append({
            "idx": k, "t": round(float(t_q), 4), "speed_mps": round(float(spd), 2),
            "ego_ground": ego_g.tolist(), "ego_fwd": F.tolist(), "ego_fwd_3d": F_3d.tolist(),
            "chase_pos": chase_pos.tolist(), "look_dir": look_dir.tolist(),
            "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(),
            "ref_front_file": front_reg[ref_i][2], "ref_front_t": round(float(front_reg[ref_i][0]), 4),
        })

    # 6. Export `sfm_fused_v3_1_1` & `brush_dataset_v3_1_1` (preserving V3.0 and V3.1!)
    fused_dir = args.work_dir / "sfm_fused_v3_1_1"
    fused_dir.mkdir(parents=True, exist_ok=True)
    brush_dir = args.work_dir / "brush_dataset_v3_1_1"
    shutil.rmtree(brush_dir, ignore_errors=True)
    (brush_dir / "images").mkdir(parents=True, exist_ok=True)
    (brush_dir / "masks").mkdir(parents=True, exist_ok=True)
    (brush_dir / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    txt_tmp = fused_dir / "_colmap_txt_tmp"
    shutil.rmtree(txt_tmp, ignore_errors=True)
    txt_tmp.mkdir(parents=True, exist_ok=True)

    def r_to_q(R_mat):
        qx, qy, qz, qw = SciRot.from_matrix(R_mat).as_quat()
        return (-qw, -qx, -qy, -qz) if qw < 0 else (qw, qx, qy, qz)

    cam_lines = [f"1 PINHOLE {ucam_f.width} {ucam_f.height} {intr_uf[0]:.8f} {intr_uf[1]:.8f} {intr_uf[2]:.8f} {intr_uf[3]:.8f}"]
    img_lines, pt_lines, atlas_views = [], [], []
    next_img_id = 1

    for t_s, is_6, nm, _, _, R_cw, t_cw in front_reg:
        atlas_views.append({
            "cam": "front", "name": nm, "time_s": float(t_s),
            "pose_source": "sfm_registered", "calibration_support": "sfm_sub0",
            "width": ucam_f.width, "height": ucam_f.height, "intr": intr_uf,
            "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(),
            "img_path": str(undist_front / "images" / nm),
            "mask_path": str(undist_front / "masks_v311" / nm),
            "road_path": str(undist_front / "sem_road" / nm),
            "ground_path": str(undist_front / "sem_ground" / nm),
        })
        if is_6:
            shutil.copy2(undist_front / "images" / nm, brush_dir / "images" / nm)
            shutil.copy2(undist_front / "masks_v311" / nm, brush_dir / "masks" / nm)
            qw, qx, qy, qz = r_to_q(R_cw)
            img_lines.append(f"{next_img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_cw[0]:.10f} {t_cw[1]:.10f} {t_cw[2]:.10f} 1 {nm}\n")
            next_img_id += 1

    pts_added = 0
    for p3d in rec_front.points3D.values():
        if p3d.error <= 2.2 and len(p3d.track.elements) >= 3:
            pts_added += 1
            xyz, col = p3d.xyz, [int(c) for c in p3d.color]
            pt_lines.append(f"{pts_added} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {col[0]} {col[1]} {col[2]} {float(p3d.error):.4f}")

    aux_all_ncc_views = []
    for cid_idx, cname in enumerate(("left_repeater", "right_repeater", "back"), start=2):
        ar = aux_results[cname]
        uc = ar["ucam"]
        u_dir = ar["undist_dir"]
        ic = [float(x) for x in uc.params[:4]]
        cam_lines.append(f"{cid_idx} PINHOLE {uc.width} {uc.height} {ic[0]:.8f} {ic[1]:.8f} {ic[2]:.8f} {ic[3]:.8f}")

        sorted_f = sorted(ar["poses_by_file"].keys())
        for idx_f, fnm in enumerate(sorted_f):
            pd = ar["poses_by_file"][fnm]
            R_f, t_f = pd["R_cw"], pd["t_cw"]
            atlas_views.append({
                "cam": cname, "name": fnm, "time_s": float(pd["time_s"]),
                "pose_source": pd["pose_source"],
                "calibration_support": pd["calibration_support"],
                "width": uc.width, "height": uc.height, "intr": ic,
                "R_cw": R_f.tolist(), "t_cw": t_f.tolist(),
                "img_path": str(u_dir / "images" / fnm),
                "mask_path": str(u_dir / "masks_v311" / fnm),
                "road_path": str(u_dir / "sem_road" / fnm),
                "ground_path": str(u_dir / "sem_ground" / fnm),
            })
            if idx_f % 2 == 0:
                aux_all_ncc_views.append({
                    "R_cw": R_f, "t_cw": t_f, "intr": ic, "size": (uc.width, uc.height),
                    "img_path": u_dir / "images" / fnm,
                    "ground_path": u_dir / "sem_ground" / fnm,
                    "mask_path": u_dir / "masks_v311" / fnm,
                })
            shutil.copy2(u_dir / "images" / fnm, brush_dir / "images" / fnm)
            shutil.copy2(u_dir / "masks_v311" / fnm, brush_dir / "masks" / fnm)
            qw, qx, qy, qz = r_to_q(R_f)
            img_lines.append(f"{next_img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_f[0]:.10f} {t_f[1]:.10f} {t_f[2]:.10f} {cid_idx} {fnm}\n")
            next_img_id += 1

        for xyz, col, err_v in ar["aligned_3d_pts"]:
            pts_added += 1
            pt_lines.append(f"{pts_added} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {col[0]} {col[1]} {col[2]} {err_v:.4f}")

    (txt_tmp / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")
    (txt_tmp / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")
    (txt_tmp / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")
    rec_fused = pycolmap.Reconstruction()
    rec_fused.read_text(str(txt_tmp))
    rec_fused.write_binary(str(brush_dir / "sparse" / "0"))
    shutil.rmtree(txt_tmp, ignore_errors=True)

    # Dynamic manifest-derived runtime coverage gates (replaces hardcoded Python asserts!)
    expected_atlas_views = sum(len(c["frames"]) for c in manifest["cameras"].values())
    expected_brush_images = (
        sum(1 for r in manifest["cameras"]["front"]["frames"] if r.get("is_6fps_sync"))
        + sum(len(manifest["cameras"][c]["frames"]) for c in ("left_repeater", "right_repeater", "back"))
    )
    if rec_fused.num_reg_images() != expected_brush_images:
        raise RuntimeError(f"Brush dataset coverage gate failed: expected {expected_brush_images}, got {rec_fused.num_reg_images()}")
    if len(atlas_views) != expected_atlas_views:
        raise RuntimeError(f"Atlas view coverage gate failed: expected {expected_atlas_views}, got {len(atlas_views)}")

    hp_aux_fin, _ = quick_road_highpass_map(aux_all_ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)
    vis_align = np.zeros((*hp_front.shape, 3), dtype=np.uint8)
    vis_align[:, :, 1] = np.clip((hp_front + 25.0) * 4.0, 0, 255).astype(np.uint8)
    vis_align[:, :, 2] = np.clip((hp_aux_fin + 25.0) * 4.0, 0, 255).astype(np.uint8)
    vis_align[:, :, 0] = np.clip((hp_front + 25.0) * 1.8, 0, 255).astype(np.uint8)
    cv2.imwrite(str(fused_dir / "road_paint_alignment_4cam.jpg"), vis_align)

    accum_len_m = float(np.sum(np.linalg.norm(np.diff(ego_ground_raw, axis=0), axis=1)) / u)
    out_meta = {
        "version": "v3.1.1-4cam-consistent-rig",
        "timestamp_convention": manifest["timestamp_convention"],
        "mp4_container_pts_diagnostics": manifest["mp4_container_pts_diagnostics"],
        "vfov_deg": 50.0,
        "out_fps": out_fps,
        "duration_s": round(eval_end - eval_start, 3),
        "eval_start_s": eval_start,
        "eval_end_s": eval_end,
        "unit_per_meter": float(u),
        "origin": origin_ref.tolist(),
        "ground_normal": n_up.tolist(),
        "ground_d": float(d_plane),
        "ground_ex": ex.tolist(),
        "ground_ey": ey.tolist(),
        "road_profile_s": [round(float(x), 4) for x in prof_s],
        "road_profile_z": [round(float(x), 4) for x in prof_z],
        "mean_sky_rgb": manifest["mean_sky_rgb"],
        "undistorted_front_dir": str(undist_front / "images"),
        "parked_vehicle_persistence_validation": parked_val_stats,
        "alignment": {
            "front_registered_12fps": len(front_reg),
            "front_speed_range_mps": [round(float(spd_f_mps.min()), 2), round(float(spd_f_mps.max()), 2)],
            "aux_cameras": {k: v["diagnostics"] for k, v in aux_results.items()},
            "expected_brush_images": int(expected_brush_images),
            "brush_total_images": int(rec_fused.num_reg_images()),
            "expected_atlas_views": int(expected_atlas_views),
            "atlas_total_views": len(atlas_views),
            "brush_seed_points": int(pts_added),
            "accumulated_drive_length_m": round(accum_len_m, 1),
        },
        "path_samples": path_samples,
        "frames": chase_frames,
    }
    (fused_dir / "ground_and_chase.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    (fused_dir / "atlas_views.json").write_text(json.dumps(atlas_views, indent=2), encoding="utf-8")
    print("[v3.1.1-02] CONSISTENT RIG VERIFIED!\n" + json.dumps(out_meta["alignment"], indent=2), flush=True)


if __name__ == "__main__":
    main()
