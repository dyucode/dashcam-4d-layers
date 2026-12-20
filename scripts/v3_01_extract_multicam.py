#!/usr/bin/env python3
"""
V3 Step 1: Multi-Camera Extraction & Semantic/Motion Segmentation (`work/scene01_v3`)
  - Extracts all 4 synchronized 4-Cam Surround cameras (`27.0s .. 46.0s`, 19.0s window):
      * `front` at 12.0 fps (228 frames: even indices 0,2,4.. = 6.0 fps for SfM/Brush; all 228 frames = 12.0 fps for dense Ground Atlas)
      * `left_repeater`, `right_repeater`, `back` at 6.0 fps (114 frames each, timestamp-locked to `front` even indices)
  - Applies calibrated per-camera ego-body, mirror-housing, fisheye-bezel, and ego-ground-shadow polygon masks
  - Runs SegFormer-B2 Cityscapes + YOLO11m-seg
  - Distinguishes MOVING vehicles vs STATIC PARKED vehicles via KLT optical-flow + RANSAC Fundamental Matrix
    + tire-contact local background flow consistency:
      * `masks_colmap`: excludes ego + sky + all vehicles/pedestrians (pure static architectural/terrain SfM)
      * `masks_brush`: excludes ego + sky + MOVING vehicles/pedestrians ONLY, preserving verified STATIC PARKED cars!
      * `sem/ground`, `sem/road`: clean ground/road masks excluding ego shadow & all vehicles for clean Ground Atlas
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
from ultralytics import YOLO

ROAD_CLASSES = {0}
GROUND_EXT_CLASSES = {0, 1, 9}  # road + sidewalk + terrain
SKY_CLASS = 10
SEM_PERSON_RIDER = {11, 12, 17, 18}
SEM_ALL_DYN = {11, 12, 13, 14, 15, 16, 17, 18}

YOLO_ALWAYS_DYN = {0, 1, 3}     # person, bicycle, motorcycle
YOLO_VEHICLES = {2, 5, 7}       # car, bus, truck


def build_camera_ego_masks(cam: str, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns `(ego_body_bool, ego_shadow_bool)` at resolution `(h, w)`:
      - `ego_body_bool`: physical car body / fender / mirror / bumper / fisheye bezel (exclude everywhere)
      - `ego_shadow_bool`: car's own moving dark shadow on nearby asphalt (exclude from Ground Atlas & Brush)
    """
    body = np.zeros((h, w), dtype=np.uint8)
    shad = np.zeros((h, w), dtype=np.uint8)

    if cam == "front":
        body[int(h * 0.93):, :] = 1
        # Bottom-right windshield glare corner
        pts = np.array([[int(w * 0.84), h], [w, int(h * 0.82)], [w, h]], dtype=np.int32)
        cv2.fillPoly(body, [pts], 1)

    elif cam == "left_repeater":
        # Left door/fender + top-left mirror housing (calibrated on 1280x960 sample_left_repeater_35s.png)
        fender = np.array([
            [0, 0],
            [int(w * 0.31), 0],
            [int(w * 0.28), int(h * 0.085)],
            [int(w * 0.14), int(h * 0.14)],
            [int(w * 0.055), int(h * 0.26)],
            [int(w * 0.072), int(h * 0.62)],
            [int(w * 0.088), h],
            [0, h],
        ], dtype=np.int32)
        cv2.fillPoly(body, [fender], 1)

    elif cam == "right_repeater":
        # Right door/fender + top-right mirror housing (calibrated on 1280x960 sample_right_repeater_35s.png)
        fender = np.array([
            [w, 0],
            [int(w * 0.68), 0],
            [int(w * 0.71), int(h * 0.09)],
            [int(w * 0.86), int(h * 0.14)],
            [int(w * 0.945), int(h * 0.26)],
            [int(w * 0.930), int(h * 0.62)],
            [int(w * 0.915), h],
            [w, h],
        ], dtype=np.int32)
        cv2.fillPoly(body, [fender], 1)
        # Moving dark ego-car shadow adjacent to right wheel
        sh_pts = np.array([
            [int(w * 0.77), h],
            [int(w * 0.85), int(h * 0.72)],
            [w, int(h * 0.70)],
            [w, h],
        ], dtype=np.int32)
        cv2.fillPoly(shad, [sh_pts], 1)

    elif cam == "back":
        # Top curved trunk overhang arch + bottom bumper/plate (calibrated on sample_back_35s.png)
        xx = np.arange(w, dtype=np.float32)
        xn = (xx / float(w) - 0.5) * 2.0
        y_top = (0.058 * h + 0.38 * h * (xn ** 2)).astype(np.int32)
        y_bot = (0.765 * h + 0.11 * h * (xn ** 2)).astype(np.int32)
        for x_i in range(w):
            body[:max(0, min(h, y_top[x_i])), x_i] = 1
            body[max(0, min(h, y_bot[x_i])):, x_i] = 1
        # Moving dark ego-car ground shadow cast onto road behind rear bumper
        cv2.ellipse(
            shad,
            center=(int(w * 0.31), int(h * 0.82)),
            axes=(int(w * 0.27), int(h * 0.15)),
            angle=-6.0,
            startAngle=0,
            endAngle=360,
            color=1,
            thickness=-1,
        )
    else:
        raise ValueError(f"Unknown camera: {cam}")

    return body > 0, shad > 0


def extract_frames(video_path: Path, out_dir: Path, prefix: str, start_s: float, duration_s: float, fps: float):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start_s:.3f}",
        "-t", f"{duration_s:.3f}",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-start_number", "0",
        str(out_dir / f"{prefix}_%04d.png"),
    ]
    subprocess.run(cmd, check=True)


def classify_moving_vs_parked(
    prev_gray: np.ndarray | None,
    cur_gray: np.ndarray,
    next_gray: np.ndarray | None,
    static_bg_mask: np.ndarray,
    road_bool: np.ndarray,
    sidewalk_bool: np.ndarray,
    veh_instances: list[dict],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Classifies each YOLO vehicle instance as MOVING vs STATIC PARKED using:
      1. RANSAC Fundamental Matrix Sampson epipolar residual on tracked KLT points
      2. Local optical-flow consistency between the vehicle's lower body and the adjacent ground/curb
      3. Roadway safety gate (tiny distant vehicles or vehicles centered in active roadway without curb adjacency & flow match -> moving)
    Returns `(moving_veh_bool, parked_veh_bool, n_moving, n_parked)`.
    """
    h, w = cur_gray.shape
    moving_mask = np.zeros((h, w), dtype=np.uint8)
    parked_mask = np.zeros((h, w), dtype=np.uint8)
    if not veh_instances:
        return moving_mask > 0, parked_mask > 0, 0, 0

    ref_gray = prev_gray if prev_gray is not None else next_gray
    if ref_gray is None:
        for inst in veh_instances:
            moving_mask[inst["mask"]] = 1
        return moving_mask > 0, parked_mask > 0, len(veh_instances), 0

    # Track dense grid + Shi-Tomasi points on static background to fit epipolar geometry & local flow field
    bg_u8 = static_bg_mask.astype(np.uint8) * 255
    bg_pts = cv2.goodFeaturesToTrack(cur_gray, maxCorners=900, qualityLevel=0.01, minDistance=14, mask=bg_u8)
    F_mat = None
    bg_xy = None
    bg_flow = None

    if bg_pts is not None and len(bg_pts) >= 24:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(cur_gray, ref_gray, bg_pts, None, winSize=(21, 21), maxLevel=3)
        p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(ref_gray, cur_gray, p1, None, winSize=(21, 21), maxLevel=3)
        fb_err = np.linalg.norm((bg_pts - p0_back).reshape(-1, 2), axis=1)
        ok = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.5)
        if ok.sum() >= 20:
            pts_cur = bg_pts[ok].reshape(-1, 2)
            pts_ref = p1[ok].reshape(-1, 2)
            F_mat, _ = cv2.findFundamentalMat(pts_cur, pts_ref, cv2.FM_RANSAC, 1.5, 0.99)
            bg_xy = pts_cur
            bg_flow = pts_ref - pts_cur

    # Near-sidewalk / roadside parking proximity map
    curb_dist = cv2.distanceTransform((~sidewalk_bool).astype(np.uint8), cv2.DIST_L2, 3)

    n_mov = 0
    n_prk = 0
    for inst in veh_instances:
        m = inst["mask"]
        x1, y1, x2, y2 = inst["bbox"]
        bw, bh = x2 - x1, y2 - y1
        area = int(m.sum())

        # Very small distant cars (< 900 px) contribute < 3 splats and often include distant intersection traffic -> mask conservatively
        if area < 900 or bg_xy is None or len(bg_xy) < 20:
            moving_mask[m] = 1
            n_mov += 1
            continue

        # Sample KLT points inside vehicle mask
        m_u8 = m.astype(np.uint8) * 255
        v_pts = cv2.goodFeaturesToTrack(cur_gray, maxCorners=60, qualityLevel=0.008, minDistance=6, mask=m_u8)
        if v_pts is None or len(v_pts) < 5:
            # Dense grid fallback inside vehicle mask
            ys, xs = np.nonzero(m)
            step = max(1, len(xs) // 45)
            v_pts = np.stack([xs[::step], ys[::step]], axis=1).astype(np.float32).reshape(-1, 1, 2)

        vp1, vst, _ = cv2.calcOpticalFlowPyrLK(cur_gray, ref_gray, v_pts, None, winSize=(21, 21), maxLevel=3)
        vp0_b, vst_b, _ = cv2.calcOpticalFlowPyrLK(ref_gray, cur_gray, vp1, None, winSize=(21, 21), maxLevel=3)
        v_fb = np.linalg.norm((v_pts - vp0_b).reshape(-1, 2), axis=1)
        v_ok = (vst.ravel() == 1) & (vst_b.ravel() == 1) & (v_fb < 2.0)

        if v_ok.sum() < 4:
            moving_mask[m] = 1
            n_mov += 1
            continue

        vc = v_pts[v_ok].reshape(-1, 2)
        vr = vp1[v_ok].reshape(-1, 2)
        v_flow = vr - vc

        # Test 1: Sampson epipolar error against rigid background Fundamental Matrix (fail-closed if F unavailable!)
        sampson_med = 999.0
        if F_mat is not None and F_mat.shape == (3, 3):
            ones = np.ones((len(vc), 1), dtype=np.float64)
            x_c = np.hstack([vc.astype(np.float64), ones])
            x_r = np.hstack([vr.astype(np.float64), ones])
            Fx1 = (F_mat @ x_c.T).T
            Ftx2 = (F_mat.T @ x_r.T).T
            num = np.sum(x_r * Fx1, axis=1) ** 2
            den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-9
            sampson_med = float(np.median(np.sqrt(num / den)))

        # Test 2: Local optical flow comparison around vehicle bottom/tire contact
        xb = 0.5 * (x1 + x2)
        yb = float(y2)
        d_bg = np.hypot(bg_xy[:, 0] - xb, bg_xy[:, 1] - yb)
        near_idx = np.argsort(d_bg)[:12]
        local_bg_flow = np.median(bg_flow[near_idx], axis=0)

        # Lower-half vehicle points (closest in depth to tire-ground contact)
        low_sel = vc[:, 1] >= (y1 + 0.40 * bh)
        car_flow = np.median(v_flow[low_sel] if low_sel.sum() >= 3 else v_flow, axis=0)
        flow_diff = float(np.linalg.norm(car_flow - local_bg_flow))
        bg_mag = float(np.linalg.norm(local_bg_flow))

        # Distance from tire contact to nearest sidewalk/terrain/lot edge
        yb_i = min(h - 1, max(0, int(round(yb))))
        xb_i = min(w - 1, max(0, int(round(xb))))
        d_curb = float(curb_dist[yb_i, xb_i])

        # Parked criterion: obeys rigid epipolar geometry AND matches local ground flow AND near roadside/lot
        is_epipolar_static = sampson_med < 2.4
        is_flow_static = flow_diff < max(2.2, 0.30 * bg_mag)
        is_roadside_or_lot = d_curb < max(55.0, 0.9 * bw)

        if is_epipolar_static and is_flow_static and is_roadside_or_lot:
            parked_mask[m] = 1
            n_prk += 1
        else:
            moving_mask[m] = 1
            n_mov += 1

    return moving_mask > 0, parked_mask > 0, n_mov, n_prk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "clips"))
    ap.add_argument("--clip-prefix", type=str, default="example_clip")
    ap.add_argument("--out-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--start", type=float, default=27.0)
    ap.add_argument("--eval-start", type=float, default=30.0)
    ap.add_argument("--eval-end", type=float, default=45.0)
    ap.add_argument("--duration", type=float, default=19.0)
    args = ap.parse_args()

    cam_specs = [
        ("front", 12.0),          # 12fps dense for Ground Atlas; even frames = 6fps for SfM/Brush
        ("left_repeater", 6.0),
        ("right_repeater", 6.0),
        ("back", 6.0),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    print(f"[v3-01] Loading {seg_id} and yolo11m-seg.pt on CUDA...", flush=True)
    processor = AutoImageProcessor.from_pretrained(seg_id)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id).to("cuda").eval()
    yolo_pt = (Path(__file__).resolve().parents[1] / "yolo11m-seg.pt")
    yolo = YOLO(str(yolo_pt) if yolo_pt.exists() else "yolo11m-seg.pt")

    k_dyn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k_sky_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    sky_colors = []
    manifest_cams = {}

    for cam, fps in cam_specs:
        vid_path = args.clips_dir / f"{args.clip_prefix}-{cam}.mp4"
        assert vid_path.exists(), f"Missing video: {vid_path}"

        cam_root = args.out_dir / "cameras" / cam
        img_dir = cam_root / "images"
        road_dir = cam_root / "sem" / "road"
        ground_dir = cam_root / "sem" / "ground"
        sky_dir = cam_root / "sem" / "sky"
        dyn_all_dir = cam_root / "sem" / "dyn_all"
        dyn_mov_dir = cam_root / "sem" / "dyn_moving"
        parked_dir = cam_root / "sem" / "parked"
        colmap_mask_dir = cam_root / "masks_colmap"
        brush_mask_dir = cam_root / "masks_brush"

        for d in (road_dir, ground_dir, sky_dir, dyn_all_dir, dyn_mov_dir, parked_dir, colmap_mask_dir, brush_mask_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        print(f"\n[v3-01] Extracting `{cam}` ({args.start}s + {args.duration}s @ {fps}fps)...", flush=True)
        extract_frames(vid_path, img_dir, cam, args.start, args.duration, fps)
        img_paths = sorted(img_dir.glob(f"{cam}_*.png"))
        print(f"[v3-01] `{cam}`: {len(img_paths)} frames extracted.", flush=True)

        # Pass 1: Semantic + YOLO detection per frame (streaming to temp cache arrays of compact uint8 masks)
        # 228 frames x 1280x960 uint8 pred = ~270 MB total, very light on 16GB RAM; even lighter per camera!
        preds = []
        yolo_dets = []
        grays = []

        for p in tqdm(img_paths, desc=f"SegFormer + YOLO [{cam}]"):
            bgr = cv2.imread(str(p))
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

            inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                logits = seg_model(**inputs).logits
            up_logits = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
            pred = up_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            preds.append(pred)

            if cam == "front":
                ego_b, _ = build_camera_ego_masks(cam, h, w)
                sky_er = cv2.erode(((pred == SKY_CLASS) & (~ego_b)).astype(np.uint8) * 255, k_sky_erode) > 0
                if sky_er.sum() > 1000:
                    sky_colors.append(rgb[sky_er].mean(axis=0))

            yres = yolo.predict(bgr, conf=0.32, verbose=False, device=0)[0]
            always_dyn = np.zeros((h, w), dtype=np.uint8)
            vehs = []
            if yres.masks is not None and yres.boxes is not None:
                cls_ids = yres.boxes.cls.cpu().numpy().astype(int)
                boxes = yres.boxes.xyxy.cpu().numpy()
                for poly, cid, box in zip(yres.masks.xy, cls_ids, boxes):
                    if len(poly) < 3:
                        continue
                    pts = np.round(poly).astype(np.int32)
                    if cid in YOLO_ALWAYS_DYN:
                        cv2.fillPoly(always_dyn, [pts], 1)
                    elif cid in YOLO_VEHICLES:
                        vm = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(vm, [pts], 1)
                        vehs.append({"cid": int(cid), "bbox": [float(x) for x in box], "mask": vm > 0})
            yolo_dets.append((always_dyn > 0, vehs))

        # Pass 2: Classify moving vs static parked vehicles using temporal neighbor step (~1/6s delta)
        step_dt = 2 if fps >= 11.5 else 1
        h, w = grays[0].shape
        ego_body, ego_shadow = build_camera_ego_masks(cam, h, w)
        ego_any = ego_body | ego_shadow

        records = []
        total_mov = 0
        total_prk = 0

        for idx, p in enumerate(tqdm(img_paths, desc=f"Motion & masks [{cam}]")):
            pred = preds[idx]
            always_dyn_y, vehs = yolo_dets[idx]

            road_bool = np.isin(pred, list(ROAD_CLASSES)) & (~ego_any)
            ground_bool = np.isin(pred, list(GROUND_EXT_CLASSES)) & (~ego_any)
            sidewalk_Or_lot = np.isin(pred, [1, 2, 3, 4, 8, 9]) & (~ego_any)
            sky_raw = (pred == SKY_CLASS) & (~ego_body)
            sky_eroded = cv2.erode(sky_raw.astype(np.uint8) * 255, k_sky_erode) > 0

            sem_all_dyn = np.isin(pred, list(SEM_ALL_DYN))
            sem_person = np.isin(pred, list(SEM_PERSON_RIDER))

            all_veh_union = np.zeros((h, w), dtype=bool)
            for v in vehs:
                all_veh_union |= v["mask"]

            all_dyn_raw = sem_all_dyn | always_dyn_y | all_veh_union
            static_bg = (~ego_any) & (~sky_raw) & (~all_dyn_raw)

            prev_g = grays[idx - step_dt] if idx - step_dt >= 0 else None
            next_g = grays[idx + step_dt] if idx + step_dt < len(grays) else None

            mov_veh, prk_veh, n_m, n_p = classify_moving_vs_parked(
                prev_g, grays[idx], next_g, static_bg, road_bool, sidewalk_Or_lot, vehs
            )
            total_mov += n_m
            total_prk += n_p

            # Any semantic vehicle pixel NOT inside a verified parked YOLO instance is treated conservatively as moving
            unverified_sem_veh = np.isin(pred, [13, 14, 15, 16]) & (~prk_veh)
            moving_raw = sem_person | always_dyn_y | mov_veh | unverified_sem_veh

            all_dyn_dil = cv2.dilate(all_dyn_raw.astype(np.uint8) * 255, k_dyn) > 0
            mov_dyn_dil = cv2.dilate(moving_raw.astype(np.uint8) * 255, k_dyn) > 0
            # Ensure verified parked cars are NOT swallowed by dilation unless directly overlapped by moving object
            keep_parked = prk_veh & (~ego_any) & (~mov_veh)

            # COLMAP mask: exclude ego body/shadow + sky + ALL vehicles/people (pure static background for SfM!)
            colmap_keep = ((~ego_any) & (~sky_eroded) & (~all_dyn_dil)).astype(np.uint8) * 255

            # Brush 3DGS mask: exclude ego body/shadow + sky + MOVING vehicles/people, KEEP verified static parked cars!
            brush_keep_bool = ((~ego_any) & (~sky_eroded) & (~mov_dyn_dil)) | keep_parked
            brush_keep = brush_keep_bool.astype(np.uint8) * 255

            # Ground Atlas road & ground masks: exclude ego body/shadow and ALL vehicles (so parked cars aren't flattened onto pavement)
            road_clean = (road_bool & (~all_dyn_dil)).astype(np.uint8) * 255
            ground_clean = (ground_bool & (~all_dyn_dil)).astype(np.uint8) * 255

            assert cv2.imwrite(str(road_dir / p.name), road_clean)
            assert cv2.imwrite(str(ground_dir / p.name), ground_clean)
            assert cv2.imwrite(str(sky_dir / p.name), sky_raw.astype(np.uint8) * 255)
            assert cv2.imwrite(str(dyn_all_dir / p.name), all_dyn_dil.astype(np.uint8) * 255)
            assert cv2.imwrite(str(dyn_mov_dir / p.name), mov_dyn_dil.astype(np.uint8) * 255)
            assert cv2.imwrite(str(parked_dir / p.name), keep_parked.astype(np.uint8) * 255)
            assert cv2.imwrite(str(colmap_mask_dir / f"{p.name}.png"), colmap_keep)
            assert cv2.imwrite(str(brush_mask_dir / p.name), brush_keep)

            is_6fps_sync = (idx % 2 == 0) if fps >= 11.5 else True
            sync_slot = (idx // 2) if fps >= 11.5 else idx
            records.append({
                "idx": idx,
                "sync_slot": int(sync_slot) if is_6fps_sync else None,
                "is_6fps_sync": bool(is_6fps_sync),
                "file": p.name,
                "time_s": round(args.start + idx / fps, 4),
                "width": w,
                "height": h,
                "road_pct": round(100.0 * (road_clean > 0).mean(), 2),
                "parked_pct": round(100.0 * keep_parked.mean(), 2),
                "moving_pct": round(100.0 * (mov_dyn_dil > 0).mean(), 2),
            })

        # Save diagnostic overlay on middle frame to verify ego mask + moving (red) vs parked (green)
        mid_idx = len(img_paths) // 2
        vis = cv2.imread(str(img_paths[mid_idx])).copy()
        bk = cv2.imread(str(brush_mask_dir / img_paths[mid_idx].name), cv2.IMREAD_GRAYSCALE)
        pk = cv2.imread(str(parked_dir / img_paths[mid_idx].name), cv2.IMREAD_GRAYSCALE)
        mv = cv2.imread(str(dyn_mov_dir / img_paths[mid_idx].name), cv2.IMREAD_GRAYSCALE)
        # Tint masked-out ego/sky/moving dark blue-red, tint preserved parked cars bright green
        vis[bk == 0] = (vis[bk == 0].astype(np.float32) * 0.35 + np.array([40, 40, 180], dtype=np.float32) * 0.65).astype(np.uint8)
        vis[mv > 0] = (vis[mv > 0].astype(np.float32) * 0.35 + np.array([30, 30, 240], dtype=np.float32) * 0.65).astype(np.uint8)
        vis[pk > 0] = (vis[pk > 0].astype(np.float32) * 0.45 + np.array([50, 235, 80], dtype=np.float32) * 0.55).astype(np.uint8)
        cv2.imwrite(str(args.out_dir / f"mask_preview_{cam}.jpg"), vis)

        print(f"[v3-01] `{cam}` done: moving vehicle detections={total_mov}, static parked detections={total_prk}", flush=True)
        manifest_cams[cam] = {
            "video": str(vid_path),
            "fps": fps,
            "num_frames": len(records),
            "moving_detections": total_mov,
            "parked_detections": total_prk,
            "frames": records,
        }

        del preds, yolo_dets, grays

    mean_sky_rgb = np.mean(sky_colors, axis=0).tolist() if sky_colors else [148.0, 180.0, 215.0]
    manifest = {
        "version": "v3.0",
        "clip_prefix": args.clip_prefix,
        "start_s": args.start,
        "eval_start_s": args.eval_start,
        "eval_end_s": args.eval_end,
        "duration_s": args.duration,
        "mean_sky_rgb": [round(float(x), 1) for x in mean_sky_rgb],
        "cameras": manifest_cams,
    }
    (args.out_dir / "manifest_v3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[v3-01] All 4 cameras extracted & segmented! Manifest -> {args.out_dir / 'manifest_v3.json'}", flush=True)


if __name__ == "__main__":
    main()
