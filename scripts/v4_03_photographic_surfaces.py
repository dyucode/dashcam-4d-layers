#!/usr/bin/env python3
"""
V4 Step 3: Three-Layer Photographic Surface Reconstruction (`work/scene01_v4/surfaces_v4`).

Implements the joint Antigravity + Codex V4 Photographic Surface Architecture:
  1. **Quality-Competitive Strict-Asphalt Road Atlas** (`road_atlas_rgba.png` + `road_conf.png`):
     - Eliminates V3's `front = 100.0` priority bias! Uses balanced camera priors (`front=1.18`,
       `right=1.00`, `left=0.92`, `back=0.78`, with a mild +25% ego-lane continuity bonus only
       for `|l - l_ego| <= 2.4m & z <= 18m`) so `left_repeater` and `back` close-up observations
       (10..28 px/m) cleanly win the opposite lanes over 35m `front` grazing smears (2 px/m)!
     - Admits STRICT asphalt (`sem_road`) + 18cm gutter margin ONLY — never flattens raised
       sidewalks, mulch beds, or lawns onto `z_road(s)`!
     - Exports `road_conf.png` (continuous observation confidence from `sig_min` & interior distance)
        plus Codex diagnostic maps (`diag_winner_cam.jpg`, `diag_sig_min.jpg`).
  2. **Raised 3D Curb & Sidewalk Surface Layer** (`sidewalk_atlas_rgba.png` + `sidewalk_meta.json`):
     - Reprojects `sem_sidewalk` (concrete sidewalks & curbs) onto a dedicated raised elevation
       surface `z_sw(s) = z_road(s) + 0.15m` (eliminating the 1.25m flat-projection parallax smear!)
       and exports left/right curb profiles `l_curb_R(s)`, `l_curb_L(s)` for 3D curb-step rendering!
  3. **RANSAC-Verified Vertical Photographic Building Façade Planes** (`facade_planes.json` +
     `facade_plane_XX_rgba.png`):
     - Collects multi-view 3D SfM points projecting into `sem_building`, clusters left/right
       street-side building blocks, fits vertical architectural wall planes (`n_wall perp n_up`),
       and projects `4 cm/px` photographic façade textures with automatic transparent tree/pole
       cutouts (`alpha=0` outside `sem_building`), giving registered window grids & glass curtain
       walls direct photographic clarity!
"""
import argparse
import gc
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from tqdm import tqdm


def estimate_asphalt_gain_curves(views_by_cam: dict[str, list[dict]]) -> dict[str, np.ndarray]:
    """Row-wise smooth BGR gain equalization anchored to `front` asphalt."""
    front_views = views_by_cam["front"][::5]
    ref_vals = []
    for fv in front_views:
        im = cv2.imread(fv["img_path"])
        rd = cv2.imread(fv["road_path"], cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(fv["mask_path"], cv2.IMREAD_GRAYSCALE)
        if im is None or rd is None or mk is None:
            continue
        sel = (rd > 127) & (mk > 127)
        if sel.sum() > 2000:
            ref_vals.append(np.median(im[sel], axis=0))
    target_bgr = np.median(np.array(ref_vals), axis=0).astype(np.float32) if ref_vals else np.array([125.0, 124.0, 131.0], dtype=np.float32)
    print(f"[v4-03] Reference `front` asphalt BGR: {target_bgr.round(1).tolist()}", flush=True)

    n_bins = 24
    gain_curves = {}
    for cam, vlist in views_by_cam.items():
        H = int(vlist[0]["height"])
        if cam == "front":
            gain_curves[cam] = np.ones((H, 3), dtype=np.float32)
            continue
        bin_samples = [[] for _ in range(n_bins)]
        for v in vlist[::4]:
            im = cv2.imread(v["img_path"])
            rd = cv2.imread(v["road_path"], cv2.IMREAD_GRAYSCALE)
            mk = cv2.imread(v["mask_path"], cv2.IMREAD_GRAYSCALE)
            if im is None or rd is None or mk is None:
                continue
            valid = (rd > 127) & (mk > 127)
            if valid.sum() < 500:
                continue
            for b in range(n_bins):
                y0, y1 = (b * H) // n_bins, ((b + 1) * H) // n_bins
                vb = valid[y0:y1]
                if vb.sum() >= 100:
                    bin_samples[b].append(np.median(im[y0:y1][vb], axis=0))
        all_meds = [m for bl in bin_samples for m in bl]
        global_med = np.median(np.array(all_meds), axis=0).astype(np.float32) if all_meds else target_bgr.copy()
        bin_gains = np.zeros((n_bins, 3), dtype=np.float32)
        for b in range(n_bins):
            med_b = np.median(np.array(bin_samples[b]), axis=0).astype(np.float32) if len(bin_samples[b]) >= 3 else global_med
            bin_gains[b] = np.clip(target_bgr / np.maximum(med_b, 20.0), 0.78, 1.28)
        centers = (np.arange(n_bins, dtype=np.float32) + 0.5) * (H / float(n_bins))
        ys = np.arange(H, dtype=np.float32)
        curve = np.stack([np.interp(ys, centers, bin_gains[:, c]) for c in range(3)], axis=1).astype(np.float32)
        curve = cv2.GaussianBlur(curve.reshape(H, 1, 3), (1, 61), 14.0).reshape(H, 3)
        gain_curves[cam] = curve
    return gain_curves


def project_planar_surface_atlas(
    atlas_views: list[dict],
    gain_curves: dict[str, np.ndarray],
    origin: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    n_up: np.ndarray,
    u: float,
    s_min: float,
    l_min: float,
    W: int,
    H: int,
    res_m: float,
    s_grid: np.ndarray,
    z_surface_grid: np.ndarray,
    dz_ds_grid: np.ndarray,
    l_grid: np.ndarray,
    l_ego_of_s: np.ndarray,
    mask_key: str,
    dilate_mask_px: int = 0,
    ego_lane_front_bonus: bool = True,
    desc: str = "Surface projection",
    dz_dl_grid: np.ndarray | None = None,
    v6_consistency: bool = False,
):
    """Memory-bounded Jacobian-scored 4-camera planar/curved surface projector."""
    score1 = np.zeros((H, W), dtype=np.float32)
    rgb1 = np.zeros((H, W, 3), dtype=np.uint8)
    sig1 = np.zeros((H, W), dtype=np.float16)
    owner1 = np.full((H, W), -1, dtype=np.int8)
    time1 = np.full((H, W), -1e6, dtype=np.float32)

    score2 = np.zeros((H, W), dtype=np.float32)
    rgb2 = np.zeros((H, W, 3), dtype=np.uint8)

    cam_names = ["front", "left_repeater", "right_repeater", "back"]
    cam_id_map = {c: i for i, c in enumerate(cam_names)}
    # Balanced quality-competitive priors (Codex V4 Hypothesis 2 fix!)
    cam_cfg = {
        "front":          {"prior": 1.18, "min_z": 5.6, "max_z": 34.0, "min_sig": 2.4, "min_lat": 24.0, "max_aniso": 26.0, "s_pad": (-2.0, 36.0)},
        "left_repeater":  {"prior": 0.92, "min_z": 2.0, "max_z": 22.0, "min_sig": 2.8, "min_lat": 22.0, "max_aniso": 24.0, "s_pad": (-24.0, 6.0)},
        "right_repeater": {"prior": 1.00, "min_z": 2.0, "max_z": 22.0, "min_sig": 2.8, "min_lat": 22.0, "max_aniso": 24.0, "s_pad": (-24.0, 6.0)},
        "back":           {"prior": 0.78, "min_z": 2.3, "max_z": 16.0, "min_sig": 3.0, "min_lat": 20.0, "max_aniso": 20.0, "s_pad": (-18.0, 4.0)},
    }

    ex_u = (ex * u).astype(np.float32)
    ey_u = (ey * u).astype(np.float32)
    nz_u = (n_up * u).astype(np.float32)
    orig_f = origin.astype(np.float32)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_mask_px * 2 + 1, dilate_mask_px * 2 + 1)) if dilate_mask_px > 0 else None

    # Process `front` views FIRST so for `road_path` we learn the true forward-visible asphalt roadway envelope
    # (preventing low 0.83m fender repeaters from projecting curb stripes onto raised concrete sidewalks!)
    ordered_views = sorted(atlas_views, key=lambda x: 0 if x["cam"] == "front" else 1)
    front_l_lo = None
    front_l_hi = None
    front_done = False

    for v in tqdm(ordered_views, desc=desc):
        cam = v["cam"]
        if mask_key == "road_path" and (not front_done) and cam != "front":
            front_done = True
            has_f = score1 > 0
            f_lo = l_ego_of_s - 3.6
            f_hi = l_ego_of_s + 4.8
            valid_cols = np.zeros(W, dtype=bool)
            for xi in range(W):
                ys_f = np.nonzero(has_f[:, xi])[0]
                if len(ys_f) >= 4:
                    f_lo[xi] = float(l_grid[ys_f.min()])
                    f_hi[xi] = float(l_grid[ys_f.max()])
                    valid_cols[xi] = True
            if np.any(valid_cols):
                xs_all = np.arange(W, dtype=np.float32)
                f_lo = np.interp(xs_all, xs_all[valid_cols], f_lo[valid_cols]).astype(np.float32)
                f_hi = np.interp(xs_all, xs_all[valid_cols], f_hi[valid_cols]).astype(np.float32)
                f_lo = cv2.GaussianBlur(f_lo.reshape(1, -1), (31, 1), 7.0).ravel()
                f_hi = cv2.GaussianBlur(f_hi.reshape(1, -1), (31, 1), 7.0).ravel()
            # Expand envelope generously at real intersections where `front` flares wider (> 8.2m),
            # while keeping tight curb protection along straight sidewalk corridors!
            f_span = f_hi - f_lo
            inter_bonus = np.clip((f_span - 7.8) * 2.4, 0.0, 9.5)
            front_l_lo = f_lo - (0.65 + inter_bonus)
            front_l_hi = f_hi + (1.45 + inter_bonus)
        cfg = cam_cfg[cam]
        R = np.array(v["R_cw"], dtype=np.float32)
        t = np.array(v["t_cw"], dtype=np.float32)
        C = -R.T @ t
        fx, fy, cx, cy = [float(x) for x in v["intr"]]
        img_w, img_h = int(v["width"]), int(v["height"])

        c_s = float(np.dot((C - orig_f) / u, ex))
        s_lo = max(0, int((c_s + cfg["s_pad"][0] - s_min) / res_m))
        s_hi = min(W, int((c_s + cfg["s_pad"][1] - s_min) / res_m))
        if s_hi <= s_lo:
            continue

        p0 = R @ orig_f + t
        vx, vy, vz = R @ ex_u, R @ ey_u, R @ nz_u
        ss = s_grid[s_lo:s_hi][None, :]
        dzs = dz_ds_grid[s_lo:s_hi][None, :]
        ll = l_grid[:, None]
        if dz_dl_grid is not None:
            l_ego_sub_z = l_ego_of_s[s_lo:s_hi][None, :]
            zz = z_surface_grid[s_lo:s_hi][None, :] + dz_dl_grid[s_lo:s_hi][None, :] * np.clip(ll - l_ego_sub_z, -10.0, 10.0)
        else:
            zz = z_surface_grid[s_lo:s_hi][None, :]

        px_c = (p0[0] + ss * vx[0] + zz * vz[0]) + ll * vy[0]
        py_c = (p0[1] + ss * vx[1] + zz * vz[1]) + ll * vy[1]
        pz_c = (p0[2] + ss * vx[2] + zz * vz[2]) + ll * vy[2]

        z_m = pz_c / float(u)
        valid = (z_m >= cfg["min_z"]) & (z_m <= cfg["max_z"])
        if mask_key == "road_path" and cam != "front":
            l_ego_sub = l_ego_of_s[s_lo:s_hi][None, :]
            # Physical fender half-space rule: left_repeater NEVER crosses right curb; right_repeater NEVER crosses left curb!
            if cam == "left_repeater":
                valid &= (ll >= (l_ego_sub - 0.85))
            elif cam == "right_repeater":
                valid &= (ll <= (l_ego_sub + 0.85))
            if front_l_lo is not None and front_l_hi is not None:
                valid &= (ll >= front_l_lo[s_lo:s_hi][None, :]) & (ll <= front_l_hi[s_lo:s_hi][None, :])
        if not np.any(valid):
            continue

        inv_z = np.where(valid, 1.0 / np.maximum(pz_c, 1e-6), 0.0)
        uu = fx * px_c * inv_z + cx
        vv = fy * py_c * inv_z + cy
        valid &= (uu >= 2.0) & (uu <= img_w - 3.0) & (vv >= 2.0) & (vv <= img_h - 3.0)
        if not np.any(valid):
            continue

        m_sem = cv2.imread(v[mask_key], cv2.IMREAD_GRAYSCALE)
        m_keep = cv2.imread(v["mask_path"], cv2.IMREAD_GRAYSCALE)
        if m_sem is None or m_keep is None:
            continue
        if k_dil is not None and np.any(m_sem > 127):
            m_sem = cv2.dilate(m_sem, k_dil)
        if mask_key == "road_path" and "sidewalk_path" in v:
            m_sw_excl = cv2.imread(v["sidewalk_path"], cv2.IMREAD_GRAYSCALE)
            if m_sw_excl is not None:
                m_sem[m_sw_excl > 127] = 0

        ys, xs = np.nonzero(valid)
        u_samp, v_samp = uu[ys, xs], vv[ys, xs]
        ui, vi = np.round(u_samp).astype(np.int32), np.round(v_samp).astype(np.int32)
        ok = (m_sem[vi, ui] > 127) & (m_keep[vi, ui] > 127)
        if not np.any(ok):
            continue

        ys, xs = ys[ok], xs[ok]
        u_samp, v_samp = u_samp[ok], v_samp[ok]
        ui, vi = ui[ok], vi[ok]

        p_x, p_y, p_z = px_c[ys, xs], py_c[ys, xs], pz_c[ys, xs]
        iz = 1.0 / np.maximum(p_z, 1e-6)
        qx, qy = p_x * iz, p_y * iz
        slope = dzs[0, xs]
        dvx0, dvx1, dvx2 = vx[0] + slope * vz[0], vx[1] + slope * vz[1], vx[2] + slope * vz[2]

        j00 = fx * iz * (dvx0 - qx * dvx2)
        j01 = fx * iz * (vy[0] - qx * vy[2])
        j10 = fy * iz * (dvx1 - qy * dvx2)
        j11 = fy * iz * (vy[1] - qy * vy[2])

        tr_j = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        det_j = np.abs(j00 * j11 - j01 * j10)
        s_plus = np.sqrt(np.maximum(0.0, tr_j + 2.0 * det_j))
        s_minus = np.sqrt(np.maximum(0.0, tr_j - 2.0 * det_j))
        sig_max = 0.5 * (s_plus + s_minus)
        sig_min = 0.5 * (s_plus - s_minus)
        lat_px_m = np.hypot(j01, j11)
        aniso = sig_max / np.maximum(sig_min, 1e-4)

        jac_ok = (sig_min >= cfg["min_sig"]) & (lat_px_m >= cfg["min_lat"]) & (aniso <= cfg["max_aniso"])
        if not np.any(jac_ok):
            continue

        ys, xs = ys[jac_ok], xs[jac_ok]
        u_samp, v_samp = u_samp[jac_ok], v_samp[jac_ok]
        ui, vi = ui[jac_ok], vi[jac_ok]
        sig_min = sig_min[jac_ok]
        lat_px_m = lat_px_m[jac_ok]
        aniso = aniso[jac_ok]
        z_m_ok = z_m[ys, xs]
        px_c_ok = px_c[ys, xs]
        gx = xs + s_lo

        bgr_raw = cv2.imread(v["img_path"])
        if bgr_raw is None:
            continue
        bgr = np.clip(bgr_raw.astype(np.float32) * gain_curves[cam][:, None, :], 0, 255)
        dist_safe = cv2.distanceTransform(((m_keep > 127) & (m_sem > 127)).astype(np.uint8), cv2.DIST_L2, 3)

        # Codex V4 observation-quality score: true resolution competition!
        res_term = (np.clip(sig_min / 12.0, 0.05, 3.5) ** 1.48) * (np.clip(lat_px_m / 35.0, 0.2, 2.2) ** 0.35)
        graz_term = 1.0 / (1.0 + 0.045 * np.maximum(0.0, aniso - 6.0))
        w_near = np.clip((z_m_ok - cfg["min_z"]) / 2.2, 0.05, 1.0)
        w_far = np.clip((cfg["max_z"] - z_m_ok) / 3.2, 0.05, 1.0)
        x_norm = np.abs(u_samp - cx) / max(cx, 1.0)
        w_fov = (1.0 - 0.22 * (x_norm ** 2)) * np.clip((1.0 - x_norm) / 0.16, 0.05, 1.0)
        w_margin = np.clip(dist_safe[vi, ui] / 14.0, 0.08, 1.0)

        prior = np.full(len(ys), cfg["prior"], dtype=np.float32)
        if ego_lane_front_bonus and cam == "front":
            # Turn-invariant immediate ego-lane bonus (`|x_cam_m| <= 2.4m & z <= 18m`)
            d_ego_lat = np.abs(px_c_ok) / float(u)
            ego_core = np.clip(1.0 - (d_ego_lat - 1.8) / 1.4, 0.0, 1.0) * np.clip(1.0 - (z_m_ok - 15.0) / 5.0, 0.0, 1.0)
            prior = prior * (1.0 + 0.30 * ego_core)

        score = (prior * res_term * graz_term * w_near * w_far * w_fov * w_margin).astype(np.float32)
        s1_cur = score1[ys, gx]
        s2_cur = score2[ys, gx]
        need = score > s2_cur
        if not np.any(need):
            continue

        ys, gx = ys[need], gx[need]
        wu, wv = u_samp[need], v_samp[need]
        sc = score[need]
        sm_v = sig_min[need]
        s1_cur = s1_cur[need]

        u0, v0 = np.floor(wu).astype(np.int32), np.floor(wv).astype(np.int32)
        du, dv = (wu - u0)[:, None], (wv - v0)[:, None]
        c_bgr = (
            bgr[v0, u0] * (1.0 - du) * (1.0 - dv)
            + bgr[v0, u0 + 1] * du * (1.0 - dv)
            + bgr[v0 + 1, u0] * (1.0 - du) * dv
            + bgr[v0 + 1, u0 + 1] * du * dv
        )
        c_rgb = np.clip(c_bgr[:, ::-1], 0, 255).astype(np.uint8)

        t_v = float(v["time_s"])
        cid_v = cam_id_map[cam]
        win1 = sc > s1_cur
        win2 = ~win1
        if np.any(win1):
            y1, x1 = ys[win1], gx[win1]
            # Preserve an independent 2nd viewpoint (`diff cam` OR `>= 0.30s` apart) for photometric consistency!
            indep_old = (owner1[y1, x1] != cid_v) | (np.abs(t_v - time1[y1, x1]) >= 0.30)
            if np.any(indep_old):
                yi, xi = y1[indep_old], x1[indep_old]
                score2[yi, xi] = score1[yi, xi]
                rgb2[yi, xi] = rgb1[yi, xi]
            score1[y1, x1] = sc[win1]
            rgb1[y1, x1] = c_rgb[win1]
            sig1[y1, x1] = sm_v[win1].astype(np.float16)
            owner1[y1, x1] = cid_v
            time1[y1, x1] = t_v
        if np.any(win2):
            y2, x2 = ys[win2], gx[win2]
            if v6_consistency:
                indep2 = (owner1[y2, x2] != cid_v) | (np.abs(t_v - time1[y2, x2]) >= 0.30)
                if np.any(indep2):
                    y2i, x2i = y2[indep2], x2[indep2]
                    score2[y2i, x2i] = sc[win2][indep2]
                    rgb2[y2i, x2i] = c_rgb[win2][indep2]
            else:
                score2[y2, x2] = sc[win2]
                rgb2[y2, x2] = c_rgb[win2]

    # Frequency-aware seam blending: smooth p=3.5 blend on uniform asphalt/concrete, sharp p=10 winner on bright paint markings!
    has1 = score1 > 0
    has2 = score2 > 0
    final_rgb = rgb1.copy()
    agree_map = np.zeros((H, W), dtype=np.float32)
    both = has1 & has2
    if np.any(both):
        r_ratio = np.clip(score2[both] / np.maximum(score1[both], 1e-8), 0.0, 1.0)
        c1 = rgb1[both].astype(np.float32)
        c2 = rgb2[both].astype(np.float32)
        cdiff = np.mean(np.abs(c1 - c2), axis=1)
        agree_map[both] = np.clip(1.0 - (cdiff - 9.0) / 14.0, 0.0, 1.0)
        is_paint = (np.max(c1, axis=1) > 162.0) | (np.max(c2, axis=1) > 162.0) | (cdiff > 16.0)
        p_exp = np.where(is_paint, 10.0, 3.5)
        rp = r_ratio ** p_exp
        w2 = rp / (1.0 + rp)
        w2_gated = w2 * np.clip(1.0 - (cdiff - 18.0) / 16.0, 0.0, 1.0)
        final_rgb[both] = np.clip(c1 * (1.0 - w2_gated[:, None]) + c2 * w2_gated[:, None], 0, 255).astype(np.uint8)

    if v6_consistency:
        agree_smooth = cv2.GaussianBlur(agree_map, (11, 11), 2.5)
        d_lat_abs = np.abs(l_grid[:, None] - l_ego_of_s[None, :])
        is_front_win = (owner1 == 0)
        # Front-observed road has strong geometric reliability; low-angle repeaters REQUIRE multi-view agreement
        # and lose trust on far grazing lanes so smeared outer textures fall back cleanly to 3DGS + Difix!
        front_p = np.where(has2, 0.25 + 0.75 * agree_smooth, 0.72)
        aux_lat_gate = np.clip(1.0 - (d_lat_abs - 3.6) / 3.8, 0.0, 1.0)
        aux_sig_gate = np.clip((sig1.astype(np.float32) - 4.0) / 8.0, 0.0, 1.0)
        aux_p = np.where(has2, agree_smooth * (0.20 + 0.80 * aux_lat_gate) * aux_sig_gate, 0.0)
        photo_conf = np.where(has1, np.where(is_front_win, front_p, aux_p), 0.0).astype(np.float32)
        photo_conf = cv2.GaussianBlur(photo_conf, (9, 9), 2.0) * has1.astype(np.float32)
    else:
        photo_conf = has1.astype(np.float32)

    obs_raw = has1.astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    obs_closed = cv2.morphologyEx(obs_raw, cv2.MORPH_CLOSE, k_close)
    pinholes = (obs_closed > 0) & (obs_raw == 0)
    if np.any(pinholes):
        final_rgb[pinholes] = cv2.medianBlur(final_rgb, 3)[pinholes]

    ownership = {c: int((owner1 == cam_id_map[c]).sum()) for c in cam_names}
    return final_rgb, obs_raw, obs_closed, sig1, owner1, ownership, photo_conf


def reconstruct_photographic_facades(
    rec_fused_dir: Path,
    atlas_views: list[dict],
    gain_curves: dict[str, np.ndarray],
    origin: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    n_up: np.ndarray,
    u: float,
    prof_s: np.ndarray,
    prof_z: np.ndarray,
    out_dir: Path,
    path_sl: np.ndarray | None = None,
    facade_res_m: float = 0.04,
) -> list[dict]:
    """
    Fit RANSAC-verified vertical architectural façade planes from multi-view 3D SfM building points
    and project 4 cm/px RGBA photographic textures (with automatic transparent tree/pole cutouts!).
    """
    rec = pycolmap.Reconstruction(str(rec_fused_dir))

    cand_xyz = []
    cand_slhz = []
    for p3d in rec.points3D.values():
        if p3d.error > 2.1:
            continue
        rel = (p3d.xyz - origin) / u
        s_m = float(np.dot(rel, ex))
        l_m = float(np.dot(rel, ey))
        if path_sl is not None and len(path_sl) > 0:
            d_path = float(np.min(np.hypot(path_sl[:, 0] - s_m, path_sl[:, 1] - l_m)))
        else:
            d_path = abs(l_m)
        if d_path < 4.8 or d_path > 36.0:
            continue
        z_rd = float(np.interp(s_m, prof_s, prof_z))
        z_abs = float(np.dot(rel, n_up))
        h_m = z_abs - z_rd
        if 0.75 <= h_m <= 16.5:
            cand_xyz.append(p3d.xyz)
            cand_slhz.append((s_m, l_m, h_m, z_abs))

    if len(cand_xyz) < 40:
        print(f"[v4-03] Multi-view verified 3D building points collected: 0 (candidates={len(cand_xyz)})", flush=True)
        return []

    cand_xyz_f = np.array(cand_xyz, dtype=np.float32)
    cand_slhz_f = np.array(cand_slhz, dtype=np.float64)
    hit_counts = np.zeros(len(cand_xyz_f), dtype=np.int16)

    # Project candidate 3D points into sampled calibrated `atlas_views` (`stride=3`) to count `sem_building` hits!
    for v in atlas_views[::3]:
        mb = cv2.imread(v["building_path"], cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(v["mask_path"], cv2.IMREAD_GRAYSCALE)
        if mb is None or mk is None or (mb > 127).sum() < 400:
            continue
        R = np.array(v["R_cw"], dtype=np.float32)
        tv = np.array(v["t_cw"], dtype=np.float32)
        fx, fy, cx, cy = [float(x) for x in v["intr"]]
        iw, ih = int(v["width"]), int(v["height"])

        pc = cand_xyz_f @ R.T + tv
        zm = pc[:, 2] / float(u)
        in_z = (zm >= 2.2) & (zm <= 36.0)
        if not np.any(in_z):
            continue
        idxs = np.nonzero(in_z)[0]
        p_sub = pc[idxs]
        ui = np.round(fx * (p_sub[:, 0] / p_sub[:, 2]) + cx).astype(np.int32)
        vi = np.round(fy * (p_sub[:, 1] / p_sub[:, 2]) + cy).astype(np.int32)
        in_im = (ui >= 0) & (ui < iw) & (vi >= 0) & (vi < ih)
        if not np.any(in_im):
            continue
        idxs = idxs[in_im]
        ui, vi = ui[in_im], vi[in_im]
        is_b = (mb[vi, ui] > 127) & (mk[vi, ui] > 127)
        hit_counts[idxs[is_b]] += 1

    verified = hit_counts >= 2
    pts_arr = cand_slhz_f[verified]
    print(f"[v4-03] Multi-view verified 3D building points collected: {len(pts_arr)} (from {len(cand_xyz_f)} elevated candidates)", flush=True)
    if len(pts_arr) < 80:
        return []
    facades_out = []
    rng = np.random.default_rng(42)

    s_min_b, s_max_b = float(pts_arr[:, 0].min()), float(pts_arr[:, 0].max())
    plane_id = 0

    # Classify points into right/left of local ego path tangent so turns & straight streets work identically!
    if path_sl is not None and len(path_sl) >= 4:
        tang_sl = np.gradient(path_sl, axis=0)
        tang_sl /= np.linalg.norm(tang_sl, axis=1, keepdims=True) + 1e-9
        dists2 = (pts_arr[:, 0:1] - path_sl[None, :, 0]) ** 2 + (pts_arr[:, 1:2] - path_sl[None, :, 1]) ** 2
        ni = np.argmin(dists2, axis=1)
        # 2D cross product `t_s * dl - t_l * ds`: > 0 is left of driving direction, < 0 is right!
        signed_lat = tang_sl[ni, 0] * (pts_arr[:, 1] - path_sl[ni, 1]) - tang_sl[ni, 1] * (pts_arr[:, 0] - path_sl[ni, 0])
        side_groups = [("right", signed_lat < -4.5), ("left", signed_lat > 4.5)]
    else:
        side_groups = [("right", pts_arr[:, 1] < -4.5), ("left", pts_arr[:, 1] > 4.5)]

    for side_name, side_mask in side_groups:
        # Maintain a global remaining point pool per corridor side so adjacent windows NEVER fit duplicate parallel planes!
        global_rem = pts_arr[side_mask].copy()
        accepted_planes_side = []  # list of (ctr_2d, t_2d, n_2d, u0_m, u1_m)
        if len(global_rem) < 120:
            continue
        for s_win0 in np.arange(math.floor(s_min_b), math.ceil(s_max_b), 34.0):
            for _ in range(2):
                win_mask = (global_rem[:, 0] >= s_win0 - 2.0) & (global_rem[:, 0] <= s_win0 + 38.0)
                if int(win_mask.sum()) < 110:
                    break
                rem = global_rem[win_mask]
                sl_2d = rem[:, :2]
                best_inl = None
                best_cnt = 0
                for _it in range(280):
                    i1, i2 = rng.choice(len(sl_2d), size=2, replace=False)
                    d = sl_2d[i2] - sl_2d[i1]
                    dn = float(np.hypot(d[0], d[1]))
                    if dn < 2.5:
                        continue
                    t_2d = d / dn
                    n_2d = np.array([-t_2d[1], t_2d[0]])
                    mid_p = 0.5 * (sl_2d[i1] + sl_2d[i2])
                    if n_2d[1] * (-mid_p[1]) < 0:
                        n_2d = -n_2d
                    dist = np.abs((sl_2d - sl_2d[i1]) @ n_2d)
                    inl = dist <= 0.18
                    cnt = int(inl.sum())
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_inl = inl

                if best_inl is None or best_cnt < 110:
                    break

                in_pts_local = rem[best_inl]
                ctr_2d = np.median(in_pts_local[:, :2], axis=0)
                _, _, vt = np.linalg.svd(in_pts_local[:, :2] - ctr_2d, full_matrices=False)
                t_2d = vt[0]
                if t_2d[0] < 0:
                    t_2d = -t_2d
                n_2d = np.array([-t_2d[1], t_2d[0]])
                if n_2d[1] * (-ctr_2d[1]) < 0:
                    n_2d = -n_2d
                # Orient `t_2d` left-to-right when facing the front of the building (`(n_up x n_wall) . t_wall > 0`)
                # so storefront signage (e.g. `CHOCOLATE STORE`, `ALCATRAZ`) is right-way-round in both PNG & 3D!
                t_try_w = t_2d[0] * ex + t_2d[1] * ey
                n_try_w = n_2d[0] * ex + n_2d[1] * ey
                if float(np.dot(np.cross(n_up, n_try_w), t_try_w)) < 0:
                    t_2d = -t_2d

                # Gather all globally consistent inliers along this infinite line within `[s_win0 - 10, s_win0 + 46]`
                g_dist = np.abs((global_rem[:, :2] - ctr_2d) @ n_2d)
                g_s_ok = (global_rem[:, 0] >= s_win0 - 10.0) & (global_rem[:, 0] <= s_win0 + 46.0)
                inl_global = (g_dist <= 0.20) & g_s_ok
                in_pts = global_rem[inl_global]
                # Remove consumed points + nearby 0.45m band so no parallel ghost wall can re-fit the same facade!
                consume_global = (g_dist <= 0.45) & g_s_ok
                global_rem = global_rem[~consume_global]
                if len(in_pts) < 120:
                    continue

                # Trim `u` strictly to contiguous dense 3D-inlier bins (`0.75m` bins, >=3 pts/bin) so plane STOPS at L-corners!
                u_all = (in_pts[:, :2] - ctr_2d) @ t_2d
                u_lo_raw, u_hi_raw = float(u_all.min()), float(u_all.max())
                nb = max(4, int(math.ceil((u_hi_raw - u_lo_raw) / 0.75)))
                hist_u, edges_u = np.histogram(u_all, bins=nb, range=(u_lo_raw, u_hi_raw + 1e-3))
                dense_bins = cv2.morphologyEx((hist_u >= 3).astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)).ravel() > 0
                if not np.any(dense_bins):
                    continue
                # Find longest contiguous dense run of bins (strict corner-to-corner span!)
                best_run = (0, 0)
                cur_s = None
                for bi_u, is_d in enumerate(dense_bins):
                    if is_d and cur_s is None:
                        cur_s = bi_u
                    elif (not is_d) and cur_s is not None:
                        if (bi_u - cur_s) > (best_run[1] - best_run[0]):
                            best_run = (cur_s, bi_u)
                        cur_s = None
                if cur_s is not None and (len(dense_bins) - cur_s) > (best_run[1] - best_run[0]):
                    best_run = (cur_s, len(dense_bins))

                u0_m = float(edges_u[best_run[0]])
                u1_m = float(edges_u[best_run[1]])
                keep_u = (u_all >= u0_m) & (u_all <= u1_m)
                in_pts = in_pts[keep_u]
                u_coords = u_all[keep_u]
                if len(in_pts) < 110:
                    continue

                # Global duplicate/parallel-wall check against already accepted planes on this side
                is_dup = False
                for p_ctr, p_t, p_n, pu0, pu1 in accepted_planes_side:
                    if float(np.dot(n_2d, p_n)) > math.cos(math.radians(28.0)):
                        perp_sep = abs(float(np.dot(ctr_2d - p_ctr, p_n)))
                        # Project endpoints onto `p_t` to check longitudinal overlap
                        end_a = float(np.dot((ctr_2d + u0_m * t_2d) - p_ctr, p_t))
                        end_b = float(np.dot((ctr_2d + u1_m * t_2d) - p_ctr, p_t))
                        ov_u = min(max(end_a, end_b), pu1) - max(min(end_a, end_b), pu0)
                        if perp_sep < 3.5 and ov_u > 2.0:
                            is_dup = True
                            break
                if is_dup:
                    continue

                z_abs_coords = in_pts[:, 3]
                s_mid_plane = float(ctr_2d[0] + 0.5 * (u0_m + u1_m) * t_2d[0])
                z_gnd_plane = float(np.interp(s_mid_plane, prof_s, prof_z))
                z0_m = max(z_gnd_plane + 0.15, float(np.percentile(z_abs_coords, 3)) - 0.35)
                z1_m = min(z_gnd_plane + 16.5, float(np.percentile(z_abs_coords, 98)) + 0.55)

                u_span = u1_m - u0_m
                z_span = z1_m - z0_m
                if u_span < 7.0 or z_span < 3.0:
                    continue

                t_wall_w = t_2d[0] * ex + t_2d[1] * ey
                t_wall_w /= np.linalg.norm(t_wall_w) + 1e-9
                n_wall_w = n_2d[0] * ex + n_2d[1] * ey
                n_wall_w /= np.linalg.norm(n_wall_w) + 1e-9
                p_center_w = origin + (ctr_2d[0] * u) * ex + (ctr_2d[1] * u) * ey

                fw = int(round(u_span / facade_res_m))
                fh = int(round(z_span / facade_res_m))
                if fw < 80 or fh < 56 or fw > 3600 or fh > 1200:
                    continue

                # Build anisotropic 3D-inlier support mask (tight 0.65m horizontal clamp at corners, 1.8m vertical window fill!)
                # Row 0 = `z1_m` (TOP of building), Row `fh-1` = `z0_m` (BOTTOM of building) -> right-side-up PNG!
                inl_support = np.zeros((fh, fw), dtype=np.uint8)
                ix_inl = np.clip(((u_coords - u0_m) / facade_res_m).astype(np.int32), 0, fw - 1)
                iy_inl = np.clip(((z1_m - z_abs_coords) / facade_res_m).astype(np.int32), 0, fh - 1)
                inl_support[iy_inl, ix_inl] = 255
                rx_px = max(16, int(round(2.40 / facade_res_m)))
                ry_px = max(24, int(round(2.60 / facade_res_m)))
                k_sup = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rx_px * 2 + 1, ry_px * 2 + 1))
                inl_support_bool = cv2.dilate(inl_support, k_sup) > 0

                # Also mask out any region where verified 3D building points lie BEHIND the plane by >0.55m (L-corner recessed wall!)
                behind_sel = (
                    (np.abs(((pts_arr[:, :2] - ctr_2d) @ t_2d) - 0.5 * (u0_m + u1_m)) <= 0.5 * u_span + 0.5)
                    & (((pts_arr[:, :2] - ctr_2d) @ n_2d) < -0.55)
                )
                if int(behind_sel.sum()) >= 15:
                    b_pts = pts_arr[behind_sel]
                    bx = np.clip((((b_pts[:, :2] - ctr_2d) @ t_2d - u0_m) / facade_res_m).astype(np.int32), 0, fw - 1)
                    by = np.clip(((z1_m - b_pts[:, 3]) / facade_res_m).astype(np.int32), 0, fh - 1)
                    recess_mask = np.zeros((fh, fw), dtype=np.uint8)
                    recess_mask[by, bx] = 255
                    recess_bool = cv2.dilate(recess_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 51))) > 0
                    # Only carve where recess points outnumber plane inliers locally
                    recess_only = recess_bool & (~(cv2.dilate(inl_support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 25))) > 0))
                    inl_support_bool &= ~recess_only

                uu_m = (u0_m + (np.arange(fw, dtype=np.float32) + 0.5) * facade_res_m)[None, :]
                zz_m = (z1_m - (np.arange(fh, dtype=np.float32) + 0.5) * facade_res_m)[:, None]

                f_score1 = np.zeros((fh, fw), dtype=np.float32)
                f_rgb1 = np.zeros((fh, fw, 3), dtype=np.uint8)
                f_score2 = np.zeros((fh, fw), dtype=np.float32)
                f_rgb2 = np.zeros((fh, fw, 3), dtype=np.uint8)

                t_wu = (t_wall_w * u).astype(np.float32)
                nz_wu = (n_up * u).astype(np.float32)
                pc_f = p_center_w.astype(np.float32)
                nw_f = n_wall_w.astype(np.float32)

                for v in atlas_views[::2]:
                    cam = v["cam"]
                    R = np.array(v["R_cw"], dtype=np.float32)
                    tv = np.array(v["t_cw"], dtype=np.float32)
                    C = -R.T @ tv
                    d_perp_m = float(np.dot((C - pc_f) / u, nw_f))
                    if d_perp_m < 2.4 or d_perp_m > 33.0:
                        continue
                    c_u_wall = float(np.dot((C - pc_f) / u, t_wall_w))
                    if c_u_wall < u0_m - 25.0 or c_u_wall > u1_m + 25.0:
                        continue

                    fx, fy, cx, cy = [float(x) for x in v["intr"]]
                    iw, ih = int(v["width"]), int(v["height"])

                    p0 = R @ pc_f + tv
                    vu = R @ t_wu
                    vz = R @ nz_wu

                    px_c = p0[0] + uu_m * vu[0] + zz_m * vz[0]
                    py_c = p0[1] + uu_m * vu[1] + zz_m * vz[1]
                    pz_c = p0[2] + uu_m * vu[2] + zz_m * vz[2]
                    zm = pz_c / float(u)
                    val = inl_support_bool & (zm >= 2.5) & (zm <= 35.0)
                    if not np.any(val):
                        continue
                    iz = np.where(val, 1.0 / np.maximum(pz_c, 1e-6), 0.0)
                    upx = fx * px_c * iz + cx
                    vpx = fy * py_c * iz + cy
                    val &= (upx >= 2.0) & (upx <= iw - 3.0) & (vpx >= 2.0) & (vpx <= ih - 3.0)
                    if not np.any(val):
                        continue

                    mb = cv2.imread(v["building_path"], cv2.IMREAD_GRAYSCALE)
                    mk = cv2.imread(v["mask_path"], cv2.IMREAD_GRAYSCALE)
                    if mb is None or mk is None or (mb > 127).sum() < 400:
                        continue

                    ys, xs = np.nonzero(val)
                    us_f, vs_f = upx[ys, xs], vpx[ys, xs]
                    ui, vi = np.round(us_f).astype(np.int32), np.round(vs_f).astype(np.int32)
                    ok = (mb[vi, ui] > 127) & (mk[vi, ui] > 127)
                    if not np.any(ok):
                        continue
                    ys, xs = ys[ok], xs[ok]
                    us_f, vs_f, ui, vi = us_f[ok], vs_f[ok], ui[ok], vi[ok]

                    ray_len_u = np.sqrt(px_c[ys, xs] ** 2 + py_c[ys, xs] ** 2 + pz_c[ys, xs] ** 2)
                    cos_inc = np.clip((d_perp_m * float(u)) / np.maximum(ray_len_u, 1e-5), 0.0, 1.0)
                    px_per_m = (fx / np.maximum(zm[ys, xs], 1.0)) * cos_inc
                    ok_q = (cos_inc >= 0.36) & (px_per_m >= 15.5)
                    if not np.any(ok_q):
                        continue
                    ys, xs = ys[ok_q], xs[ok_q]
                    us_f, vs_f = us_f[ok_q], vs_f[ok_q]
                    sc = ((px_per_m[ok_q] / 30.0) ** 1.35) * (cos_inc[ok_q] ** 1.05)

                    need = sc > f_score2[ys, xs]
                    if not np.any(need):
                        continue
                    ys, xs = ys[need], xs[need]
                    wu, wv, sc = us_f[need], vs_f[need], sc[need]

                    bgr_im = cv2.imread(v["img_path"])
                    if bgr_im is None:
                        continue
                    bgr_im = np.clip(bgr_im.astype(np.float32) * gain_curves[cam][:, None, :], 0, 255)
                    u0i, v0i = np.floor(wu).astype(np.int32), np.floor(wv).astype(np.int32)
                    du, dv = (wu - u0i)[:, None], (wv - v0i)[:, None]
                    cb = (
                        bgr_im[v0i, u0i] * (1.0 - du) * (1.0 - dv)
                        + bgr_im[v0i, u0i + 1] * du * (1.0 - dv)
                        + bgr_im[v0i + 1, u0i] * (1.0 - du) * dv
                        + bgr_im[v0i + 1, u0i + 1] * du * dv
                    )
                    crgb = np.clip(cb[:, ::-1], 0, 255).astype(np.uint8)

                    s1_c = f_score1[ys, xs]
                    w1 = sc > s1_c
                    w2 = ~w1
                    if np.any(w1):
                        y1, x1 = ys[w1], xs[w1]
                        f_score2[y1, x1] = f_score1[y1, x1]
                        f_rgb2[y1, x1] = f_rgb1[y1, x1]
                        f_score1[y1, x1] = sc[w1]
                        f_rgb1[y1, x1] = crgb[w1]
                    if np.any(w2):
                        y2, x2 = ys[w2], xs[w2]
                        f_score2[y2, x2] = sc[w2]
                        f_rgb2[y2, x2] = crgb[w2]

                # Patch-smoothed (`24 cm`) multi-view photometric check: rejects off-plane geometry WITHOUT punching swiss-cheese holes on 4cm mullions!
                both_v = (f_score1 > 0) & (f_score2 > 0)
                b1 = cv2.GaussianBlur(f_rgb1.astype(np.float32), (13, 13), 4.5)
                b2 = cv2.GaussianBlur(f_rgb2.astype(np.float32), (13, 13), 4.5)
                cdiff_patch = np.mean(np.abs(b1 - b2), axis=2)
                mv_consistent = both_v & (cdiff_patch <= 42.0)

                obs_f = mv_consistent.astype(np.uint8) * 255
                # Heal narrow (<28cm = 7px) specular mullion slits strictly where best-view building texture exists (`f_score1 > 0`),
                # while stripping isolated confetti islands (< 1.0 m^2 = 625 px)!
                obs_f = cv2.morphologyEx(obs_f, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                obs_f[f_score1 <= 0] = 0
                num_lbl, lbl_im, stats_lbl, _ = cv2.connectedComponentsWithStats((obs_f > 0).astype(np.uint8), connectivity=8)
                clean_obs = np.zeros_like(obs_f)
                for lid in range(1, num_lbl):
                    if stats_lbl[lid, cv2.CC_STAT_AREA] >= 625:
                        clean_obs[lbl_im == lid] = 255
                obs_f = clean_obs

                cov_f = float((obs_f > 0).mean())
                if cov_f < 0.24:
                    continue

                accepted_planes_side.append((ctr_2d.copy(), t_2d.copy(), n_2d.copy(), u0_m, u1_m))
                f_rgb = f_rgb1.copy()
                dist_f = cv2.distanceTransform((obs_f > 0).astype(np.uint8), cv2.DIST_L2, 3)
                alpha_f = (np.clip((dist_f - 0.5) / 5.0, 0.0, 1.0) * 255.0).astype(np.uint8)

                tex_name = f"facade_plane_{plane_id:02d}_rgba.png"
                cv2.imwrite(str(out_dir / tex_name), np.dstack([f_rgb[:, :, ::-1], alpha_f]))

                # 4 world corners: p00 (u0, z0 bottom-left), p10 (u1, z0 bottom-right), p11 (u1, z1 top-right), p01 (u0, z1 top-left)
                p00 = (p_center_w + (u0_m * u) * t_wall_w + (z0_m * u) * n_up).tolist()
                p10 = (p_center_w + (u1_m * u) * t_wall_w + (z0_m * u) * n_up).tolist()
                p11 = (p_center_w + (u1_m * u) * t_wall_w + (z1_m * u) * n_up).tolist()
                p01 = (p_center_w + (u0_m * u) * t_wall_w + (z1_m * u) * n_up).tolist()

                facades_out.append({
                    "id": plane_id,
                    "side": side_name,
                    "s_center_m": round(s_mid_plane, 2),
                    "l_center_m": round(float(ctr_2d[1]), 2),
                    "inlier_3d_points": int(len(in_pts)),
                    "span_u_m": round(u_span, 2),
                    "span_z_m": round(z_span, 2),
                    "valid_texel_coverage_pct": round(cov_f * 100.0, 1),
                    "texture_file": tex_name,
                    "width_px": fw,
                    "height_px": fh,
                    "normal_world": n_wall_w.tolist(),
                    "corners_world": [p00, p10, p11, p01],
                })
                print(
                    f"[v4-03] Fitted photographic façade #{plane_id:02d} ({side_name}, s={s_mid_plane:.1f}m, l={ctr_2d[1]:.1f}m): "
                    f"{u_span:.1f}m x {z_span:.1f}m ({len(in_pts)} 3D inliers, {cov_f*100:.1f}% clean building texels)",
                    flush=True,
                )
                plane_id += 1

    return facades_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--fused-sub", type=str, default="sfm_fused_v4")
    ap.add_argument("--brush-sub", type=str, default="brush_dataset_v4")
    ap.add_argument("--out-sub", type=str, default="surfaces_v4")
    ap.add_argument("--res-m", type=float, default=0.035)
    ap.add_argument("--lateral-pad-m", type=float, default=18.0)
    ap.add_argument("--curb-height-m", type=float, default=0.15)
    ap.add_argument("--facades-only", action="store_true")
    ap.add_argument("--v6-consistency", action="store_true", help="Enable V6 multi-view photometric consistency + 2D cross-slope + safe 3DGS fallback")
    args = ap.parse_args()

    fused_dir = args.work_dir / args.fused_sub
    out_dir = args.work_dir / args.out_sub
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((fused_dir / "ground_and_chase.json").read_text(encoding="utf-8"))
    atlas_views = json.loads((fused_dir / "atlas_views.json").read_text(encoding="utf-8"))

    u = float(meta["unit_per_meter"])
    origin = np.array(meta["origin"], dtype=np.float64)
    n_up = np.array(meta["ground_normal"], dtype=np.float64)
    ex = np.array(meta["ground_ex"], dtype=np.float64)
    ey = np.array(meta["ground_ey"], dtype=np.float64)
    prof_s = np.array(meta["road_profile_s"], dtype=np.float64)
    prof_z = np.array(meta["road_profile_z"], dtype=np.float64)
    prof_dzdl = np.array(meta["road_profile_dz_dl"], dtype=np.float64) if "road_profile_dz_dl" in meta else None

    path_pts = np.array([p["pos"] for p in meta["path_samples"]], dtype=np.float64)
    rel = (path_pts - origin) / u
    s_vals, l_vals = rel @ ex, rel @ ey

    s_min = float(np.floor(s_vals.min() - 14.0))
    s_max = float(np.ceil(s_vals.max() + 38.0))
    l_min = float(np.floor(l_vals.min() - args.lateral_pad_m))
    l_max = float(np.ceil(l_vals.max() + args.lateral_pad_m))

    W = int(round((s_max - s_min) / args.res_m))
    H = int(round((l_max - l_min) / args.res_m))
    s_grid = (s_min + (np.arange(W, dtype=np.float32) + 0.5) * args.res_m)
    z_road_grid = np.interp(s_grid.astype(np.float64), prof_s, prof_z).astype(np.float32)
    dz_dl_grid = np.interp(s_grid.astype(np.float64), prof_s, prof_dzdl).astype(np.float32) if (prof_dzdl is not None and args.v6_consistency) else None
    dz_ds_grid = np.gradient(z_road_grid, float(args.res_m)).astype(np.float32)
    l_grid = (l_min + (np.arange(H, dtype=np.float32) + 0.5) * args.res_m)

    order_s = np.argsort(s_vals)
    l_ego_of_s = np.interp(s_grid.astype(np.float64), s_vals[order_s], l_vals[order_s]).astype(np.float32)

    views_by_cam = {}
    for v in atlas_views:
        views_by_cam.setdefault(v["cam"], []).append(v)
    gain_curves = estimate_asphalt_gain_curves(views_by_cam)

    if args.facades_only and (out_dir / "surfaces_meta.json").exists():
        print("[v4-03] `--facades-only`: Re-fitting RANSAC Vertical Photographic Building Façade Planes onto existing surfaces_v4...", flush=True)
        surfaces_meta = json.loads((out_dir / "surfaces_meta.json").read_text(encoding="utf-8"))
        for old_f in out_dir.glob("facade_plane_*_rgba.png"):
            old_f.unlink()
        facades = reconstruct_photographic_facades(
            args.work_dir / args.brush_sub / "sparse" / "0",
            atlas_views, gain_curves, origin, ex, ey, n_up, u, prof_s, prof_z, out_dir,
            path_sl=np.column_stack([s_vals, l_vals]), facade_res_m=0.04,
        )
        surfaces_meta["photographic_facades_count"] = len(facades)
        surfaces_meta["photographic_facades"] = facades
        (out_dir / "surfaces_meta.json").write_text(json.dumps(surfaces_meta, indent=2), encoding="utf-8")
        print(f"[v4-03] Updated {out_dir / 'surfaces_meta.json'} with {len(facades)} verified photographic façade planes!", flush=True)
        return

    # =========================================================================
    # 1. STRICT ASPHALT-ONLY ROAD ATLAS (Quality-Competitive, No Sidewalk Smear)
    # =========================================================================
    print(f"[v4-03] Layer 1/3: Building Strict-Asphalt Road Atlas ({W}x{H} @ {args.res_m*100:.1f} cm/px, v6_consistency={args.v6_consistency})...", flush=True)
    rd_rgb, rd_obs_raw, rd_obs_closed, rd_sig_min, rd_owner, rd_ownership, rd_photo_conf = project_planar_surface_atlas(
        atlas_views, gain_curves, origin, ex, ey, n_up, u,
        s_min, l_min, W, H, args.res_m, s_grid, z_road_grid, dz_ds_grid, l_grid, l_ego_of_s,
        mask_key="road_path", dilate_mask_px=4, ego_lane_front_bonus=True,
        desc="Layer 1: Strict-Asphalt Road Atlas",
        dz_dl_grid=dz_dl_grid,
        v6_consistency=args.v6_consistency,
    )

    dist_rd = cv2.distanceTransform((rd_obs_closed > 0).astype(np.uint8), cv2.DIST_L2, 5)
    alpha_geom = np.clip((dist_rd - 0.5) / 14.0, 0.0, 1.0)
    if args.v6_consistency:
        # Keep solid textured asphalt across ALL observed lanes (zero grey voids!), while gating `rd_conf_u8`
        # strictly by `rd_photo_conf` so verified lanes stay 0% Difix locked & outer lanes get Difix polished!
        rd_alpha = (alpha_geom * 255.0).astype(np.uint8)
        sig_conf = np.clip((rd_sig_min.astype(np.float32) - 3.2) / 10.0, 0.0, 1.0)
        edge_conf = np.clip((dist_rd - 2.0) / 18.0, 0.0, 1.0)
        rd_conf_u8 = (sig_conf * edge_conf * rd_photo_conf * 255.0).astype(np.uint8)
        p_crop = np.clip(rd_photo_conf[:, W // 4 : min(W, W // 4 + int(75.0 / args.res_m))], 0.0, 1.0)
        p_vis = cv2.applyColorMap((p_crop * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        ph_c = max(240, int(p_crop.shape[0] * (1600.0 / max(1, p_crop.shape[1]))))
        cv2.imwrite(str(out_dir / "diag_photo_conf.jpg"), cv2.resize(p_vis, (1600, ph_c), interpolation=cv2.INTER_AREA))
    else:
        rd_alpha = (alpha_geom * 255.0).astype(np.uint8)
        sig_conf = np.clip((rd_sig_min.astype(np.float32) - 3.2) / 10.0, 0.0, 1.0)
        edge_conf = np.clip((dist_rd - 2.0) / 18.0, 0.0, 1.0)
        rd_conf_u8 = (sig_conf * edge_conf * 255.0).astype(np.uint8)

    if not cv2.imwrite(str(out_dir / "road_atlas_rgba.png"), np.dstack([rd_rgb[:, :, ::-1], rd_alpha])):
        raise RuntimeError("Failed writing road_atlas_rgba.png")
    cv2.imwrite(str(out_dir / "road_observed_raw_mask.png"), rd_obs_raw)
    cv2.imwrite(str(out_dir / "road_conf.png"), rd_conf_u8)

    # Extract smooth left/right asphalt curb boundaries `l_curb_R(s)`, `l_curb_L(s)` for 3D curb riser step!
    n_curb_bins = 260
    curb_s = np.linspace(s_min, s_max, n_curb_bins)
    curb_l_right = np.full(n_curb_bins, -6.5, dtype=np.float64)
    curb_l_left = np.full(n_curb_bins, +10.5, dtype=np.float64)
    for bi in range(n_curb_bins):
        x0 = max(0, int(((curb_s[bi] - 1.0) - s_min) / args.res_m))
        x1 = min(W, int(((curb_s[bi] + 1.0) - s_min) / args.res_m))
        if x1 > x0:
            col_any = (rd_obs_closed[:, x0:x1] > 0).mean(axis=1) > 0.35
            if np.any(col_any):
                ys_on = np.nonzero(col_any)[0]
                curb_l_right[bi] = float(l_grid[ys_on.min()])
                curb_l_left[bi] = float(l_grid[ys_on.max()])

    # Codex diagnostic images (mid-drive 75m crop): winning camera ownership & `sig_min` resolution!
    mid_x0 = W // 4
    mid_x1 = min(W, mid_x0 + int(75.0 / args.res_m))
    prev_bgr = rd_rgb[:, mid_x0:mid_x1, ::-1].copy()
    scale_p = 1600.0 / max(1, prev_bgr.shape[1])
    ph = max(240, int(prev_bgr.shape[0] * scale_p))
    cv2.imwrite(str(out_dir / "road_atlas_preview.jpg"), cv2.resize(prev_bgr, (1600, ph), interpolation=cv2.INTER_AREA))

    cam_palette = np.array([[80, 220, 100], [255, 170, 50], [70, 90, 255], [220, 80, 220]], dtype=np.uint8)  # BGR: front=green, left=blue-orange, right=red, back=purple
    own_crop = rd_owner[:, mid_x0:mid_x1]
    own_vis = np.zeros((*own_crop.shape, 3), dtype=np.uint8)
    for cid in range(4):
        own_vis[own_crop == cid] = cam_palette[cid]
    cv2.imwrite(str(out_dir / "diag_winner_cam.jpg"), cv2.resize(own_vis, (1600, ph), interpolation=cv2.INTER_NEAREST))

    sig_crop = np.clip(rd_sig_min[:, mid_x0:mid_x1].astype(np.float32) / 25.0, 0.0, 1.0)
    sig_vis = cv2.applyColorMap((sig_crop * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    sig_vis[own_crop < 0] = 0
    cv2.imwrite(str(out_dir / "diag_sig_min.jpg"), cv2.resize(sig_vis, (1600, ph), interpolation=cv2.INTER_AREA))

    rd_cov_pct = round(float((rd_obs_raw > 0).mean() * 100.0), 2)
    print(f"[v4-03] Strict-Asphalt Road Atlas complete! Coverage: {rd_cov_pct}% | Ownership: {rd_ownership}", flush=True)

    # Keep boolean mask of interior asphalt so sidewalk atlas doesn't overlap road interior, then free large buffers!
    interior_road_bool = dist_rd > 6.0
    del rd_rgb, rd_obs_raw, rd_obs_closed, rd_sig_min, rd_owner, dist_rd, sig_conf, edge_conf, rd_conf_u8
    gc.collect()

    # =========================================================================
    # 2. RAISED +15cm CURB & SIDEWALK ATLAS (`z_sw(s) = z_road(s) + 0.15m`)
    # =========================================================================
    print(f"[v4-03] Layer 2/3: Building Raised +{args.curb_height_m*100:.0f}cm Sidewalk Atlas...", flush=True)
    z_sw_grid = z_road_grid + float(args.curb_height_m)
    sw_rgb, sw_obs_raw, sw_obs_closed, sw_sig_min, _, sw_ownership, _ = project_planar_surface_atlas(
        atlas_views, gain_curves, origin, ex, ey, n_up, u,
        s_min, l_min, W, H, args.res_m, s_grid, z_sw_grid, dz_ds_grid, l_grid, l_ego_of_s,
        mask_key="sidewalk_path", dilate_mask_px=3, ego_lane_front_bonus=False,
        desc="Layer 2: Raised +15cm Sidewalk Atlas",
    )
    sw_obs_closed[interior_road_bool] = 0
    dist_sw = cv2.distanceTransform((sw_obs_closed > 0).astype(np.uint8), cv2.DIST_L2, 5)
    sw_alpha = (np.clip((dist_sw - 0.5) / 10.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    sw_conf_u8 = (np.clip((sw_sig_min.astype(np.float32) - 3.5) / 11.0, 0.0, 1.0) * np.clip((dist_sw - 1.0) / 12.0, 0.0, 1.0) * 230.0).astype(np.uint8)

    cv2.imwrite(str(out_dir / "sidewalk_atlas_rgba.png"), np.dstack([sw_rgb[:, :, ::-1], sw_alpha]))
    cv2.imwrite(str(out_dir / "sidewalk_conf.png"), sw_conf_u8)
    sw_prev = sw_rgb[:, mid_x0:mid_x1, ::-1].copy()
    sw_prev[sw_alpha[:, mid_x0:mid_x1] == 0] = 0
    cv2.imwrite(str(out_dir / "sidewalk_atlas_preview.jpg"), cv2.resize(sw_prev, (1600, ph), interpolation=cv2.INTER_AREA))

    sw_cov_pct = round(float((sw_alpha > 0).mean() * 100.0), 2)
    print(f"[v4-03] Raised Sidewalk Atlas complete! Coverage: {sw_cov_pct}% | Ownership: {sw_ownership}", flush=True)
    del sw_rgb, sw_obs_raw, sw_obs_closed, sw_sig_min, dist_sw, sw_alpha, sw_conf_u8, interior_road_bool
    gc.collect()

    # =========================================================================
    # 3. RANSAC-VERIFIED VERTICAL PHOTOGRAPHIC BUILDING FAÇADE PLANES
    # =========================================================================
    print("[v4-03] Layer 3/3: Fitting RANSAC Vertical Photographic Building Façade Planes...", flush=True)
    facades = reconstruct_photographic_facades(
        args.work_dir / args.brush_sub / "sparse" / "0",
        atlas_views, gain_curves, origin, ex, ey, n_up, u, prof_s, prof_z, out_dir,
        path_sl=np.column_stack([s_vals, l_vals]), facade_res_m=0.04,
    )

    surfaces_meta = {
        "version": "v4.0-3layer-photographic-surfaces",
        "origin": origin.tolist(),
        "ex": ex.tolist(),
        "ey": ey.tolist(),
        "n_up": n_up.tolist(),
        "unit_per_meter": u,
        "s_min": s_min,
        "s_max": s_max,
        "l_min": l_min,
        "l_max": l_max,
        "res_m": args.res_m,
        "width_px": W,
        "height_px": H,
        "curb_height_m": args.curb_height_m,
        "road_profile_s": meta["road_profile_s"],
        "road_profile_z": meta["road_profile_z"],
        "curb_profile_s": [round(float(x), 3) for x in curb_s],
        "curb_l_right": [round(float(x), 3) for x in curb_l_right],
        "curb_l_left": [round(float(x), 3) for x in curb_l_left],
        "road_atlas_coverage_pct": rd_cov_pct,
        "road_camera_texel_ownership": rd_ownership,
        "sidewalk_atlas_coverage_pct": sw_cov_pct,
        "sidewalk_camera_texel_ownership": sw_ownership,
        "photographic_facades_count": len(facades),
        "photographic_facades": facades,
    }
    (out_dir / "surfaces_meta.json").write_text(json.dumps(surfaces_meta, indent=2), encoding="utf-8")
    print(f"[v4-03] Wrote {out_dir / 'surfaces_meta.json'} ({len(facades)} verified photographic façade planes!)", flush=True)


if __name__ == "__main__":
    main()
