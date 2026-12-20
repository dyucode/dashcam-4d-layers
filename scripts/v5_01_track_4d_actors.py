#!/usr/bin/env python3
"""
V5 Step 1 (4D Dynamic Layer): Multi-Camera 3D Pedestrian, Cyclist & Moving Vehicle
Reconstruction and 24.0 fps Smooth Trajectory Synthesis (`work/<scene>/actors_4d`).

Why V5 is critical for dense urban traffic & pedestrian streets:
  - Static 3DGS + Road Atlas MUST mask out moving cars & walking pedestrians (`masks_brush = 0`)
    so the street doesn't fill up with 30-meter ghost blurs.
  - V5 recovers EVERY masked-out moving vehicle (`car`, `SUV/truck`, `bus`) and EVERY
    walking pedestrian / cyclist (`person`, `bicycle`, `motorcycle`) across all 4 calibrated
    12fps cameras (`front`, `left_repeater`, `right_repeater`, `back`), lifts their exact
    ground-contact coordinates `(X, Y, Z)` onto our curved 3D road/sidewalk surface `z_ground(s, l)`,
    fuses overlapping multi-camera sightings, links smooth 3D trajectories at `24.0 fps`,
    extracts real car paint RGB colors & high-res alpha-matted pedestrian RGBA sprites,
    and exports `actors_4d/tracks_24fps.json` for 3D depth-occluded 4x MSAA rendering!
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

PED_CLASSES = {0, 1, 3}   # person, bicycle, motorcycle
VEH_CLASSES = {2, 5, 7}   # car, bus, truck


def extract_clean_car_paint_rgb(rgb_im: np.ndarray, inst_mask: np.ndarray) -> list[float]:
    """Recover true unshaded sRGB body paint albedo of a detected vehicle (excluding dark glass/tires & glare)."""
    ys, xs = np.nonzero(inst_mask)
    if len(ys) < 40:
        return [0.76, 0.78, 0.81]
    y_min, y_max = float(ys.min()), float(ys.max())
    # Middle body band (32% .. 78% from top of bbox avoids roof glass & rubber tires)
    body_band = (ys >= y_min + 0.32 * (y_max - y_min)) & (ys <= y_min + 0.78 * (y_max - y_min))
    if body_band.sum() >= 25:
        pix = rgb_im[ys[body_band], xs[body_band]].astype(np.float32)
    else:
        pix = rgb_im[ys, xs].astype(np.float32)

    luma = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
    p85_luma = float(np.percentile(luma, 85))
    if p85_luma < 65.0:
        # Genuinely black / charcoal dark vehicle: preserve deep dark metallic finish
        dark_rgb = np.percentile(pix, 62, axis=0) / 255.0 * 1.10
        return [round(float(x), 4) for x in np.clip(dark_rgb, 0.07, 0.24)]

    # Filter out black tires/dark tinted windows (`luma < 35`) and blown specular sun-glint (`> 246`)
    mid_valid = (luma >= 35.0) & (luma <= 246.0)
    if mid_valid.mean() >= 0.22:
        pix = pix[mid_valid]
    # Use 78th-percentile lit panel RGB * 1.32 albedo recovery so white/silver cars in street shadow stay white!
    lit_rgb = (np.percentile(pix, 78, axis=0) / 255.0) * 1.32
    mean_c = float(np.mean(lit_rgb))
    sat_boost = np.clip(mean_c + (lit_rgb - mean_c) * 1.22, 0.08, 0.95)
    return [round(float(x), 4) for x in sat_boost]


def intersect_curved_ground(
    C_w: np.ndarray,
    ray_w: np.ndarray,
    origin: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    n_up: np.ndarray,
    u: float,
    prof_s: np.ndarray,
    prof_z: np.ndarray,
    dh_curb: float = 0.0,
) -> tuple[np.ndarray | None, float]:
    """Intersect 3D camera ray `C_w + t * ray_w` with curved ground `z_road(s) + dh_curb`."""
    ray_up = float(np.dot(ray_w, n_up))
    if ray_up > -0.028:
        return None, -1.0
    rel_c = (C_w - origin) / u
    h_cam_m = float(np.dot(rel_c, n_up))
    s_est = float(np.dot(rel_c, ex))
    dist_m = -1.0
    p_w = None
    for _ in range(3):
        z_gnd = float(np.interp(s_est, prof_s, prof_z)) + dh_curb
        h_diff = h_cam_m - z_gnd
        if h_diff <= 0.15:
            return None, -1.0
        dist_m = h_diff / (-ray_up)
        p_w = C_w + (dist_m * u) * ray_w
        s_est = float(np.dot((p_w - origin) / u, ex))
    if p_w is None or dist_m < 2.2 or dist_m > 38.0:
        return None, -1.0
    return p_w, dist_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--fused-sub", type=str, default="sfm_fused_v4")
    ap.add_argument("--out-sub", type=str, default="actors_4d")
    args = ap.parse_args()

    fused_dir = args.work_dir / args.fused_sub
    out_dir = args.work_dir / args.out_sub
    sprites_dir = out_dir / "sprites"
    sprites_dir.mkdir(parents=True, exist_ok=True)
    for old_sp in sprites_dir.glob("*.png"):
        old_sp.unlink()

    traj = json.loads((fused_dir / "ground_and_chase.json").read_text(encoding="utf-8"))
    atlas_views = json.loads((fused_dir / "atlas_views.json").read_text(encoding="utf-8"))

    u = float(traj["unit_per_meter"])
    origin = np.array(traj["origin"], dtype=np.float64)
    n_up = np.array(traj["ground_normal"], dtype=np.float64)
    ex = np.array(traj["ground_ex"], dtype=np.float64)
    ey = np.array(traj["ground_ey"], dtype=np.float64)
    prof_s = np.array(traj["road_profile_s"], dtype=np.float64)
    prof_z = np.array(traj["road_profile_z"], dtype=np.float64)
    path_pts_w = np.array([p["pos"] for p in traj["path_samples"]], dtype=np.float64)
    path_rel = (path_pts_w - origin) / u
    path_sl = np.column_stack([path_rel @ ex, path_rel @ ey])
    gains_bgr = {k: np.array(v, dtype=np.float32) for k, v in traj.get("camera_color_gains_bgr", {}).items()}

    yolo_path = (Path(__file__).resolve().parents[1] / "yolo11m-seg.pt")
    yolo = YOLO(str(yolo_path if yolo_path.exists() else "yolo11m-seg.pt"))

    cam_priority = {"front": 1.25, "left_repeater": 1.05, "right_repeater": 1.05, "back": 0.90}
    raw_dets = []
    sprite_counter = 0

    print(f"[v5-01] Detecting & 3D ground-lifting dynamic vehicles & pedestrians across {len(atlas_views)} calibrated 4-cam views...", flush=True)
    for v in tqdm(atlas_views, desc="4D Actor 3D Lifting"):
        cam = v["cam"]
        t_s = float(v["time_s"])
        bgr = cv2.imread(v["img_path"])
        mk_brush = cv2.imread(v["mask_path"], cv2.IMREAD_GRAYSCALE)
        mk_sw = cv2.imread(v["sidewalk_path"], cv2.IMREAD_GRAYSCALE)
        if bgr is None or mk_brush is None:
            continue
        if cam in gains_bgr:
            bgr = np.clip(bgr.astype(np.float32) * gains_bgr[cam][None, None, :], 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = bgr.shape[:2]

        R_cw = np.array(v["R_cw"], dtype=np.float64)
        t_cw = np.array(v["t_cw"], dtype=np.float64)
        C_w = -R_cw.T @ t_cw
        fx, fy, cx, cy = [float(x) for x in v["intr"]]

        yres = yolo.predict(bgr, conf=0.26, classes=list(PED_CLASSES | VEH_CLASSES), verbose=False, device=0)[0]
        if yres.masks is None or yres.boxes is None or len(yres.boxes) == 0:
            continue

        cids = yres.boxes.cls.cpu().numpy().astype(int)
        confs = yres.boxes.conf.cpu().numpy().astype(float)
        boxes = yres.boxes.xyxy.cpu().numpy()

        for poly, cid, conf_v, box in zip(yres.masks.xy, cids, confs, boxes):
            if len(poly) < 3:
                continue
            if cid in VEH_CLASSES and conf_v < 0.32:
                continue
            x1, y1, x2, y2 = [float(b) for b in box]
            bw, bh = x2 - x1, y2 - y1
            # Reject tiny specks or detections truncated at bottom/side image edge (relaxed slightly for sidewalk crowds)
            min_bh = 20.0 if cid in PED_CLASSES else 26.0
            min_bw = 9.0 if cid in PED_CLASSES else 12.0
            edge_x = 2.0 if cid in PED_CLASSES else 4.0
            edge_y = 4.0 if cid in PED_CLASSES else 7.0
            if bh < min_bh or bw < min_bw or y2 >= ih - edge_y or x1 <= edge_x or x2 >= iw - (edge_x + 1.0):
                continue

            inst_m = np.zeros((ih, iw), dtype=np.uint8)
            cv2.fillPoly(inst_m, [np.round(poly).astype(np.int32)], 1)
            m_bool = inst_m > 0
            area_px = int(m_bool.sum())
            min_area = 135 if cid in PED_CLASSES else 220
            if area_px < min_area:
                continue

            # Partition check against `masks_brush`:
            # Static parked cars have `mk_brush == 255` and are ALREADY inside static 3DGS -> skip them!
            masked_out_ratio = float((mk_brush[m_bool] == 0).mean())
            if cid in VEH_CLASSES and masked_out_ratio < 0.45:
                continue

            ys, xs = np.nonzero(m_bool)
            v_bot = float(np.percentile(ys, 97))
            v_top = float(np.percentile(ys, 3))
            bot_band = ys >= np.percentile(ys, 86)
            u_bot = float(np.median(xs[bot_band])) if np.any(bot_band) else 0.5 * (x1 + x2)

            on_sw = False
            if mk_sw is not None:
                yb_i = min(ih - 1, max(0, int(round(v_bot))))
                xb_i = min(iw - 1, max(0, int(round(u_bot))))
                sw_patch = mk_sw[max(0, yb_i - 6):min(ih, yb_i + 8), max(0, xb_i - 10):min(iw, xb_i + 11)]
                on_sw = bool(sw_patch.size > 0 and (sw_patch > 127).mean() > 0.25)

            dh_curb = 0.15 if (on_sw and cid in PED_CLASSES) else 0.0
            ray_c_raw = np.array([(u_bot - cx) / fx, (v_bot - cy) / fy, 1.0], dtype=np.float64)
            ray_c_norm = float(np.linalg.norm(ray_c_raw)) + 1e-12
            ray_c = ray_c_raw / ray_c_norm
            ray_w = R_cw.T @ ray_c
            ray_up = float(np.dot(ray_w, n_up))

            if cid in VEH_CLASSES:
                p_contact, dist_m = intersect_curved_ground(C_w, ray_w, origin, ex, ey, n_up, u, prof_s, prof_z, dh_curb=0.0)
                if p_contact is None:
                    continue
            else:
                # Hybrid Ground-Ray + Metric-Height 3D Lifting for Pedestrians & Cyclists:
                # Low 0.83m fender repeaters & raised urban sidewalks/promenades have shallow foot rays (`ray_up ~ -0.01..+0.01`),
                # where flat ground-ray intersection overshoots by 2x. Apparent metric height `dist_bh` is invariant to sidewalk steps!
                if ray_up > 0.035:
                    continue
                asp_raw = bw / max(bh, 1.0)
                if cid in (1, 3):
                    h_prior = 1.62
                elif asp_raw > 0.56:
                    h_prior = 1.32
                else:
                    h_prior = 1.68
                dist_bh = ((fy * h_prior) / max(bh, 12.0)) * ray_c_norm
                p_ray, dist_ray = intersect_curved_ground(C_w, ray_w, origin, ex, ey, n_up, u, prof_s, prof_z, dh_curb=dh_curb)
                if p_ray is not None and ray_up <= -0.065 and (0.58 * dist_bh <= dist_ray <= 1.42 * dist_bh):
                    dist_m = 0.68 * dist_ray + 0.32 * dist_bh
                else:
                    dist_m = dist_bh
                if dist_m < 2.0 or dist_m > 34.0:
                    continue
                p_est = C_w + (dist_m * u) * ray_w
                rel_est = (p_est - origin) / u
                s_est_p = float(np.dot(rel_est, ex))
                l_est_p = float(np.dot(rel_est, ey))
                curb_off = 0.15 if (on_sw or abs(l_est_p) > 2.2) else 0.0
                z_est_p = float(np.interp(s_est_p, prof_s, prof_z)) + curb_off
                p_contact = origin + (s_est_p * u) * ex + (l_est_p * u) * ey + (z_est_p * u) * n_up

            horiz_ray = ray_w - float(np.dot(ray_w, n_up)) * n_up
            hn = float(np.linalg.norm(horiz_ray))
            if hn < 1e-6:
                continue
            horiz_ray /= hn

            if cid in VEH_CLASSES:
                # Shift from visible near bumper/tire contact to vehicle wheelbase center!
                half_len_shift = 2.55 if cid in (5, 7) else 1.75
                p_center = p_contact + (half_len_shift * u) * horiz_ray
                rel = (p_center - origin) / u
                s_m = float(np.dot(rel, ex))
                l_m = float(np.dot(rel, ey))
                d_corridor = float(np.min(np.hypot(path_sl[:, 0] - s_m, path_sl[:, 1] - l_m)))
                if d_corridor > 26.0:
                    continue
                z_m = float(np.interp(s_m, prof_s, prof_z))
                paint_rgb = extract_clean_car_paint_rgb(rgb, m_bool)
                scale_xyz = [1.18, 1.08, 1.22] if cid in (5, 7) else [1.0, 1.0, 1.0]
                raw_dets.append({
                    "kind": "vehicle",
                    "subkind": "truck_suv" if cid in (5, 7) else "car",
                    "t": t_s,
                    "cam": cam,
                    "s": s_m,
                    "l": l_m,
                    "z": z_m,
                    "dist_m": dist_m,
                    "quality": float(area_px * conf_v * cam_priority.get(cam, 1.0)),
                    "paint_rgb": paint_rgb,
                    "scale_xyz": scale_xyz,
                })
            else:
                # Pedestrian or cyclist: save clean alpha-matted RGBA sprite!
                rel = (p_contact - origin) / u
                s_m = float(np.dot(rel, ex))
                l_m = float(np.dot(rel, ey))
                d_corridor = float(np.min(np.hypot(path_sl[:, 0] - s_m, path_sl[:, 1] - l_m)))
                if d_corridor > 28.0 or dist_m > 32.0:
                    continue
                z_m = float(np.dot((p_contact - origin) / u, n_up))

                # Metric height consistent with hybrid 3D depth `z_cam_m = dist_m / ray_c_norm`
                z_cam_m = dist_m / ray_c_norm
                if z_cam_m <= 0.5:
                    continue
                h_est_m = (bh * z_cam_m) / max(fy, 1.0)
                h_ped_m = float(np.clip(h_est_m, 1.28, 1.90))
                aspect = float(np.clip(bw / max(bh, 1.0), 0.26, 0.82))
                w_ped_m = float(np.clip(h_ped_m * aspect, 0.44, 1.35))

                # Crop tight bbox + soft 1.5px anti-aliased RGBA alpha mask
                pad = 3
                ix0, iy0 = max(0, int(math.floor(x1)) - pad), max(0, int(math.floor(y1)) - pad)
                ix1, iy1 = min(iw, int(math.ceil(x2)) + pad), min(ih, int(math.ceil(y2)) + pad)
                if (ix1 - ix0) < 10 or (iy1 - iy0) < 20:
                    continue
                crop_bgr = bgr[iy0:iy1, ix0:ix1]
                crop_a = (inst_m[iy0:iy1, ix0:ix1] * 255).astype(np.uint8)
                crop_a = cv2.GaussianBlur(crop_a, (3, 3), 0.8)
                bgra_sp = np.dstack([crop_bgr, crop_a])
                bgra_sp = cv2.resize(bgra_sp, (128, 256), interpolation=cv2.INTER_LANCZOS4)
                sp_name = f"ped_{sprite_counter:05d}.png"
                sprite_counter += 1
                cv2.imwrite(str(sprites_dir / sp_name), bgra_sp)

                raw_dets.append({
                    "kind": "pedestrian",
                    "subkind": "cyclist" if cid in (1, 3) else "walker",
                    "t": t_s,
                    "cam": cam,
                    "s": s_m,
                    "l": l_m,
                    "z": z_m,
                    "dist_m": dist_m,
                    "quality": float(area_px * conf_v * cam_priority.get(cam, 1.0)),
                    "height_m": round(h_ped_m, 3),
                    "width_m": round(w_ped_m, 3),
                    "sprite": sp_name,
                })

    # 1. Cross-camera spatial deduplication within each 12fps timestamp bucket (`round(t * 12)`)
    # Within the SAME camera YOLO NMS already separated distinct people sitting/walking shoulder-to-shoulder (use 0.24m),
    # while across DIFFERENT cameras (`front` vs `repeater`) merge overlapping sightings within 0.72m!
    fused_by_kind = {"vehicle": [], "pedestrian": []}
    for kind, merge_r_cross, merge_r_same in [("vehicle", 2.6, 2.2), ("pedestrian", 0.72, 0.24)]:
        k_dets = [d for d in raw_dets if d["kind"] == kind]
        buckets: dict[int, list[dict]] = {}
        for d in k_dets:
            buckets.setdefault(int(round(d["t"] * 12.0)), []).append(d)
        for b_idx in sorted(buckets.keys()):
            b_list = sorted(buckets[b_idx], key=lambda x: x["quality"], reverse=True)
            kept = []
            for cand in b_list:
                dup = False
                for prev in kept:
                    mr = merge_r_same if (cand["cam"] == prev["cam"]) else merge_r_cross
                    if math.hypot(cand["s"] - prev["s"], cand["l"] - prev["l"]) <= mr:
                        # Weighted average 3D position while keeping highest-quality texture/color!
                        w_p, w_c = prev["quality"], cand["quality"]
                        prev["s"] = (prev["s"] * w_p + cand["s"] * w_c) / (w_p + w_c)
                        prev["l"] = (prev["l"] * w_p + cand["l"] * w_c) / (w_p + w_c)
                        dup = True
                        break
                if not dup:
                    kept.append(dict(cand))
            fused_by_kind[kind].extend(kept)

    # 2. Multi-frame 3D constant-velocity trajectory linking
    def build_3d_tracks(dets: list[dict], kind: str) -> list[dict]:
        dets.sort(key=lambda x: x["t"])
        active_tracks = []
        finished_tracks = []
        max_gap_s = 0.55 if kind == "vehicle" else 0.55
        base_gate = 1.85 if kind == "vehicle" else 0.72
        vel_gate = 22.0 if kind == "vehicle" else 4.2

        unique_ts = sorted(set(round(d["t"], 4) for d in dets))
        for t_cur in unique_ts:
            cur_list = [d for d in dets if abs(d["t"] - t_cur) < 0.02]
            # Retire stale tracks
            still_active = []
            for tr in active_tracks:
                if (t_cur - tr["obs"][-1]["t"]) > max_gap_s:
                    finished_tracks.append(tr)
                else:
                    still_active.append(tr)
            active_tracks = still_active

            used_tr = set()
            used_det = set()
            pairs = []
            for ti, tr in enumerate(active_tracks):
                last = tr["obs"][-1]
                dt = max(1e-3, t_cur - last["t"])
                vs, vl = 0.0, 0.0
                if len(tr["obs"]) >= 2:
                    prv = tr["obs"][-2]
                    dt_p = max(0.05, last["t"] - prv["t"])
                    vs = np.clip((last["s"] - prv["s"]) / dt_p, -24.0, 24.0)
                    vl = np.clip((last["l"] - prv["l"]) / dt_p, -12.0, 12.0)
                pred_s = last["s"] + vs * dt
                pred_l = last["l"] + vl * dt
                gate = base_gate + vel_gate * dt
                for di, d in enumerate(cur_list):
                    err = math.hypot(d["s"] - pred_s, d["l"] - pred_l)
                    if err <= gate:
                        pairs.append((err, ti, di))
            pairs.sort(key=lambda x: x[0])
            for _, ti, di in pairs:
                if ti in used_tr or di in used_det:
                    continue
                active_tracks[ti]["obs"].append(cur_list[di])
                used_tr.add(ti)
                used_det.add(di)

            for di, d in enumerate(cur_list):
                if di not in used_det:
                    active_tracks.append({"kind": kind, "obs": [d]})

        finished_tracks.extend(active_tracks)
        # Require >= 5 sightings for moving vehicles, >= 3 sightings (0.25s 3D-verified) for sidewalk pedestrians/cyclists
        min_obs = 5 if kind == "vehicle" else 3
        return [tr for tr in finished_tracks if len(tr["obs"]) >= min_obs]

    veh_tracks_raw = build_3d_tracks(fused_by_kind["vehicle"], "vehicle")
    ped_tracks_raw = build_3d_tracks(fused_by_kind["pedestrian"], "pedestrian")

    # 3. Smooth & Resample onto 24.0 fps Chase Frame Timestamps (`0 .. N_frames - 1`)
    chase_frames = traj["frames"]
    ego_s_at_t = np.array([float(np.dot((np.array(f["ego_ground"]) - origin) / u, ex)) for f in chase_frames])
    ego_l_at_t = np.array([float(np.dot((np.array(f["ego_ground"]) - origin) / u, ey)) for f in chase_frames])
    ego_t_arr = np.array([float(f["t"]) for f in chase_frames])

    frame_actors = {int(f["idx"]): {"vehicles": [], "pedestrians": []} for f in chase_frames}
    summary_tracks = []
    track_uid = 0

    for tr in veh_tracks_raw:
        obs = tr["obs"]
        ts_o = np.array([o["t"] for o in obs], dtype=np.float64)
        ss_o = np.array([o["s"] for o in obs], dtype=np.float64)
        ls_o = np.array([o["l"] for o in obs], dtype=np.float64)
        med_paint = np.median(np.array([o["paint_rgb"] for o in obs], dtype=np.float64), axis=0).tolist()
        scale_xyz = obs[len(obs) // 2]["scale_xyz"]

        # Net displacement vector for stable heading fallback when slow/stopped
        net_ds = float(ss_o[-1] - ss_o[0])
        net_dl = float(ls_o[-1] - ls_o[0])
        net_dist = math.hypot(net_ds, net_dl)
        med_l_rel = float(np.median(ls_o) - np.interp(np.median(ts_o), ego_t_arr, ego_l_at_t))
        if net_dist >= 2.2:
            default_yaw = math.atan2(net_dl, net_ds)
        else:
            # Lane prior: oncoming left side (`l_rel > +2.2m`) faces `-ex` (`pi`), same-side lane faces `+ex` (`0`)
            default_yaw = math.pi if med_l_rel > 2.2 else 0.0

        t_min_tr, t_max_tr = float(ts_o[0]) - 0.05, float(ts_o[-1]) + 0.05
        for fr in chase_frames:
            idx = int(fr["idx"])
            tq = float(fr["t"])
            if tq < t_min_tr or tq > t_max_tr:
                continue
            # Ensure observed within 0.35s so tracks don't extrapolate wildly
            if float(np.min(np.abs(ts_o - tq))) > 0.35:
                continue
            w_g = np.exp(-0.5 * ((ts_o - tq) / 0.14) ** 2)
            w_g /= w_g.sum() + 1e-12
            s_q = float(np.sum(w_g * ss_o))
            l_q = float(np.sum(w_g * ls_o))
            # Never overlap ego ego vehicle footprint (`|ds| < 4.4m` and `|dl| < 1.8m`)!
            if abs(s_q - ego_s_at_t[idx]) < 4.4 and abs(l_q - ego_l_at_t[idx]) < 1.85:
                continue
            z_q = float(np.interp(s_q, prof_s, prof_z))
            p_world = (origin + (s_q * u) * ex + (l_q * u) * ey + (z_q * u) * n_up).tolist()

            # Instantaneous smoothed velocity for 3D heading
            dt_fd = 0.16
            w_a = np.exp(-0.5 * ((ts_o - (tq - dt_fd)) / 0.16) ** 2); w_a /= w_a.sum() + 1e-12
            w_b = np.exp(-0.5 * ((ts_o - (tq + dt_fd)) / 0.16) ** 2); w_b /= w_b.sum() + 1e-12
            vs = float(np.sum(w_b * ss_o) - np.sum(w_a * ss_o)) / (2.0 * dt_fd)
            vl = float(np.sum(w_b * ls_o) - np.sum(w_a * ls_o)) / (2.0 * dt_fd)
            spd_v = math.hypot(vs, vl)
            yaw_q = math.atan2(vl, vs) if spd_v >= 1.6 else default_yaw

            f_2d = math.cos(yaw_q) * ex + math.sin(yaw_q) * ey
            f_2d /= np.linalg.norm(f_2d) + 1e-9
            dz_ds = float((np.interp(s_q + 2.0, prof_s, prof_z) - np.interp(s_q - 2.0, prof_s, prof_z)) / 4.0)
            f_3d = f_2d + (dz_ds * math.cos(yaw_q)) * n_up
            f_3d /= np.linalg.norm(f_3d) + 1e-9

            frame_actors[idx]["vehicles"].append({
                "track_id": track_uid,
                "pos_world": [round(float(x), 5) for x in p_world],
                "fwd_3d": [round(float(x), 5) for x in f_3d],
                "paint_rgb": [round(float(x), 4) for x in med_paint],
                "scale_xyz": scale_xyz,
                "speed_mps": round(spd_v, 2),
            })
        summary_tracks.append({"id": track_uid, "kind": "vehicle", "obs_count": len(obs), "paint_rgb": med_paint})
        track_uid += 1

    for tr in ped_tracks_raw:
        obs = tr["obs"]
        ts_o = np.array([o["t"] for o in obs], dtype=np.float64)
        ss_o = np.array([o["s"] for o in obs], dtype=np.float64)
        ls_o = np.array([o["l"] for o in obs], dtype=np.float64)
        zs_o = np.array([o["z"] for o in obs], dtype=np.float64)
        med_h = float(np.median([o["height_m"] for o in obs]))
        med_w = float(np.median([o["width_m"] for o in obs]))

        t_min_tr, t_max_tr = float(ts_o[0]) - 0.08, float(ts_o[-1]) + 0.08
        for fr in chase_frames:
            idx = int(fr["idx"])
            tq = float(fr["t"])
            if tq < t_min_tr or tq > t_max_tr:
                continue
            nearest_i = int(np.argmin(np.abs(ts_o - tq)))
            if abs(float(ts_o[nearest_i]) - tq) > 0.34:
                continue
            w_g = np.exp(-0.5 * ((ts_o - tq) / 0.11) ** 2)
            w_g /= w_g.sum() + 1e-12
            s_q = float(np.sum(w_g * ss_o))
            l_q = float(np.sum(w_g * ls_o))
            z_q = float(np.sum(w_g * zs_o))
            if abs(s_q - ego_s_at_t[idx]) < 3.5 and abs(l_q - ego_l_at_t[idx]) < 1.5:
                continue
            p_foot = (origin + (s_q * u) * ex + (l_q * u) * ey + (z_q * u) * n_up).tolist()

            frame_actors[idx]["pedestrians"].append({
                "track_id": track_uid,
                "foot_world": [round(float(x), 5) for x in p_foot],
                "height_m": round(med_h, 3),
                "width_m": round(med_w, 3),
                "sprite": obs[nearest_i]["sprite"],
            })
        summary_tracks.append({"id": track_uid, "kind": "pedestrian", "obs_count": len(obs), "height_m": round(med_h, 2)})
        track_uid += 1

    out_payload = {
        "version": "v5.0-4d-dynamic-vehicles-and-pedestrians",
        "total_vehicle_tracks": len(veh_tracks_raw),
        "total_pedestrian_tracks": len(ped_tracks_raw),
        "tracks_summary": summary_tracks,
        "frames": {str(k): v for k, v in frame_actors.items()},
    }
    (out_dir / "tracks_24fps.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[v5-01] Reconstructed {len(veh_tracks_raw)} 4D dynamic vehicle tracks & "
        f"{len(ped_tracks_raw)} 4D dynamic pedestrian/cyclist tracks -> {out_dir / 'tracks_24fps.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
