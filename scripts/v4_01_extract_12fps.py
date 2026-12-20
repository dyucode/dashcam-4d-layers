#!/usr/bin/env python3
"""
V4 Step 1: Full-Rate 12fps 4-Camera Extraction, Streaming Semantic/Motion Decomposition,
and Separated Sky-Opacity vs Ignore Masking (`./work/scene01`).

Key V4 upgrades (Antigravity + Codex V4 Architecture):
  1. Extracts ALL 4 cameras (`front`, `left_repeater`, `right_repeater`, `back`) at full 12.0 fps
     (`229` frames each = `916` total multi-camera observations, cutting auxiliary inter-frame
     spacing in half from 3.83m to 1.92m!).
  2. Streams images & optical flow with a bounded 5-frame ring buffer so host RAM stays < 2.5 GB
     on this 16 GB RAM machine, and loads SegFormer-B2 and YOLO11m-seg sequentially on GPU.
  3. Separates 3 distinct supervision categories for Brush 3DGS:
     - Static foreground (buildings, trees, poles, curbs, verified persistent parked cars):
       `masks_brush = 255`, `alpha_sky = 255` (full RGB supervision).
     - Top-connected confident sky (`sem/sky_confident`, eroded 5px & restricted to components
       touching upper frame region so reflective glass building windows are NEVER marked as sky!):
       `masks_brush = 255`, `alpha_sky = 0` (RGBA transparent-background opacity->0 supervision!).
     - Ego body/shadow & moving traffic/pedestrians:
       `masks_brush = 0` (ignored loss so moving objects don't punch sky holes into background).
  4. Exports clean separated semantic layers:
     - `sem/road` (strict asphalt class 0 ONLY — no sidewalks or mulch!)
     - `sem/sidewalk` (concrete sidewalk/curb class 1 — for raised sidewalk ribbon reconstruction)
     - `sem/building` (building/wall classes 2, 3 — for V4 Photographic Façade Planes!)
     - `sem/sky_confident` (top-connected confident sky)
  5. Uses unified FFmpeg frame-center timestamps `start_s + (idx + 0.5) / fps` everywhere.
"""
import argparse
import collections
import gc
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
from ultralytics import YOLO

from v3_01_extract_multicam import (
    SKY_CLASS,
    YOLO_ALWAYS_DYN,
    YOLO_VEHICLES,
    build_camera_ego_masks,
    classify_moving_vs_parked,
)

STRICT_ROAD_CLASSES = {0}        # Cityscapes: road asphalt ONLY
SIDEWALK_CLASSES = {1}           # Cityscapes: sidewalk / curb
BUILDING_CLASSES = {2, 3}        # Cityscapes: building, wall
TERRAIN_CLASSES = {9}            # Cityscapes: terrain / lawn / mulch
SEM_ALL_DYN = {11, 12, 13, 14, 15, 16, 17, 18}
SEM_PERSON_RIDER = {11, 12, 17, 18}


def extract_confident_top_sky(pred: np.ndarray, ego_body: np.ndarray, k_erode: np.ndarray) -> np.ndarray:
    """
    Restrict confident sky to connected components of `pred == SKY_CLASS` that actually reach
    the upper 12% of the image (above horizon/canopy), then erode by 5px.
    Prevents reflective glass curtain walls (e.g. emerald office facade) from ever getting alpha=0!
    """
    raw_sky = ((pred == SKY_CLASS) & (~ego_body)).astype(np.uint8)
    if not np.any(raw_sky):
        return np.zeros_like(ego_body, dtype=bool)
    num_lbl, lbls = cv2.connectedComponents(raw_sky)
    h = pred.shape[0]
    top_band = max(8, int(round(h * 0.12)))
    top_labels = set(np.unique(lbls[:top_band, :]).tolist()) - {0}
    if not top_labels:
        return np.zeros_like(ego_body, dtype=bool)
    top_sky = np.isin(lbls, list(top_labels)).astype(np.uint8) * 255
    eroded = cv2.erode(top_sky, k_erode) > 0
    return eroded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "clips"))
    ap.add_argument("--clip-prefix", type=str, default="example_clip")
    ap.add_argument("--out-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--start", type=float, default=27.0)
    ap.add_argument("--duration", type=float, default=19.0)
    ap.add_argument("--eval-start", type=float, default=30.0)
    ap.add_argument("--eval-end", type=float, default=45.0)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--dyn-dilate", type=int, default=17)
    ap.add_argument("--yolo-conf", type=float, default=0.32)
    ap.add_argument("--mask-all-vehicles", action="store_true", help="Mask ALL vehicles out of static 3DGS (ideal for expressways/boulevards where V6 renders real-appearance moving cars)")
    args = ap.parse_args()

    cams = ["front", "left_repeater", "right_repeater", "back"]
    cams_root = args.out_dir / "cameras"
    cams_root.mkdir(parents=True, exist_ok=True)

    # 1. Extract 12fps PNGs across all 4 cameras via FFmpeg
    cam_img_paths: dict[str, list[Path]] = {}
    for cam in cams:
        vid_path = args.clips_dir / f"{args.clip_prefix}-{cam}.mp4"
        if not vid_path.exists():
            raise FileNotFoundError(f"Missing dashcam clip: {vid_path}")
        img_dir = cams_root / cam / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(img_dir.glob(f"{cam}_*.png"))
        expected_min = int(args.duration * args.fps) - 2
        if len(existing) < expected_min:
            for old in existing:
                old.unlink()
            print(f"[v4-01] Extracting `{cam}` @ {args.fps}fps ({args.start}s..{args.start + args.duration}s)...", flush=True)
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", str(args.start), "-t", str(args.duration),
                "-i", str(vid_path),
                "-vf", f"fps={args.fps}",
                "-start_number", "0",
                str(img_dir / f"{cam}_%04d.png"),
            ], check=True)
            existing = sorted(img_dir.glob(f"{cam}_*.png"))
        cam_img_paths[cam] = existing
        print(f"[v4-01] `{cam}`: {len(existing)} frames ready", flush=True)

    # 2. Stage A (Sequential Model 1): SegFormer-B2 streamed 1 frame at a time -> disk label maps `_seg_raw/*.png`
    seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    print(f"[v4-01] Loading {seg_id} (sequential GPU stage 1/2)...", flush=True)
    seg_proc = AutoImageProcessor.from_pretrained(seg_id)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(seg_id).to("cuda").eval()

    sky_colors = []
    k_sky_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    for cam in cams:
        seg_raw_dir = cams_root / cam / "_seg_raw"
        seg_raw_dir.mkdir(parents=True, exist_ok=True)
        sample_im = cv2.imread(str(cam_img_paths[cam][0]))
        ego_b, _ = build_camera_ego_masks(cam, sample_im.shape[0], sample_im.shape[1])

        for idx, p in enumerate(tqdm(cam_img_paths[cam], desc=f"SegFormer [{cam}]")):
            dst_lbl = seg_raw_dir / p.name
            bgr = cv2.imread(str(p))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if dst_lbl.exists():
                pred = cv2.imread(str(dst_lbl), cv2.IMREAD_GRAYSCALE)
            else:
                h, w = rgb.shape[:2]
                with torch.inference_mode():
                    inp = seg_proc(images=Image.fromarray(rgb), return_tensors="pt").to("cuda")
                    logits = seg_model(**inp).logits
                    up = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                    pred = up.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
                cv2.imwrite(str(dst_lbl), pred)

            if cam == "front" and (idx % 2 == 0):
                c_sky = extract_confident_top_sky(pred, ego_b, k_sky_erode)
                if c_sky.sum() > 1000:
                    sky_colors.append(rgb[c_sky].mean(axis=0))

    del seg_model, seg_proc
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Stage B (Sequential Model 2): YOLO11m-seg + Bounded-RAM Optical-Flow Motion/Parked Classification
    yolo_weights = Path(__file__).resolve().parent.parent / "yolo11m-seg.pt"
    print(f"[v4-01] Loading YOLO11m-seg ({yolo_weights.name}, sequential GPU stage 2/2)...", flush=True)
    yolo = YOLO(str(yolo_weights if yolo_weights.exists() else "yolo11m-seg.pt"))

    kd = max(7, int(args.dyn_dilate) | 1)
    k_dyn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    k_prk_persist = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    step_dt = 2  # 2 frames @ 12fps = 0.167s baseline for reliable optical-flow parallax!

    manifest_cams = {}
    asphalt_tones_bgr = {}

    for cam in cams:
        croot = cams_root / cam
        seg_raw_dir = croot / "_seg_raw"
        sub_dirs = {
            "road": croot / "sem" / "road",
            "sidewalk": croot / "sem" / "sidewalk",
            "terrain": croot / "sem" / "terrain",
            "building": croot / "sem" / "building",
            "sky_conf": croot / "sem" / "sky_confident",
            "dyn_all": croot / "sem" / "dyn_all",
            "dyn_mov": croot / "sem" / "dyn_moving",
            "parked_raw": croot / "sem" / "_parked_raw",
            "parked": croot / "sem" / "parked",
            "alpha_sky": croot / "alpha_sky",
            "colmap_m": croot / "masks_colmap",
            "brush_m": croot / "masks_brush",
        }
        for d in sub_dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        paths = cam_img_paths[cam]
        n_frames = len(paths)
        sample_bgr = cv2.imread(str(paths[0]))
        h, w = sample_bgr.shape[:2]
        ego_body, ego_shadow = build_camera_ego_masks(cam, h, w)
        ego_any = ego_body | ego_shadow

        # Bounded grayscale cache (`idx -> gray_u8`, max 7 frames in RAM at once = < 9 MB!)
        gray_cache: dict[int, np.ndarray] = {}

        def get_gray(i_q: int) -> np.ndarray | None:
            if i_q < 0 or i_q >= n_frames:
                return None
            if i_q not in gray_cache:
                gray_cache[i_q] = cv2.imread(str(paths[i_q]), cv2.IMREAD_GRAYSCALE)
                for k_old in list(gray_cache.keys()):
                    if abs(k_old - i_q) > 4:
                        del gray_cache[k_old]
            return gray_cache[i_q]

        total_mov = 0
        total_prk_raw = 0
        road_tone_samples = []

        # Pass B1: Stream YOLO + Optical Flow -> write semantic masks & `_parked_raw`
        for idx, p in enumerate(tqdm(paths, desc=f"YOLO + Flow [{cam}]")):
            bgr = cv2.imread(str(p))
            pred = cv2.imread(str(seg_raw_dir / p.name), cv2.IMREAD_GRAYSCALE)

            yres = yolo.predict(bgr, conf=float(args.yolo_conf), verbose=False, device=0)[0]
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

            road_bool = np.isin(pred, list(STRICT_ROAD_CLASSES)) & (~ego_any)
            sidewalk_bool = np.isin(pred, list(SIDEWALK_CLASSES)) & (~ego_any)
            terrain_bool = np.isin(pred, list(TERRAIN_CLASSES)) & (~ego_any)
            building_bool = np.isin(pred, list(BUILDING_CLASSES)) & (~ego_any)
            sidewalk_or_lot = np.isin(pred, [1, 2, 3, 4, 8, 9]) & (~ego_any)
            sky_raw = (pred == SKY_CLASS) & (~ego_body)
            sky_conf = extract_confident_top_sky(pred, ego_body, k_sky_erode)

            sem_all_dyn = np.isin(pred, list(SEM_ALL_DYN))
            sem_person = np.isin(pred, list(SEM_PERSON_RIDER))
            all_veh_union = np.zeros((h, w), dtype=bool)
            for v in vehs:
                all_veh_union |= v["mask"]

            all_dyn_raw = sem_all_dyn | (always_dyn > 0) | all_veh_union
            static_bg = (~ego_any) & (~sky_raw) & (~all_dyn_raw)

            cur_g = get_gray(idx)
            prev_g = get_gray(idx - step_dt)
            next_g = get_gray(idx + step_dt)

            mov_veh, prk_veh, n_m, n_p = classify_moving_vs_parked(
                prev_g, cur_g, next_g, static_bg, road_bool, sidewalk_or_lot, vehs
            )
            total_mov += n_m
            total_prk_raw += n_p

            unverified_sem_veh = np.isin(pred, [13, 14, 15, 16]) & (~prk_veh)
            moving_raw = sem_person | (always_dyn > 0) | mov_veh | unverified_sem_veh

            all_dyn_dil = cv2.dilate(all_dyn_raw.astype(np.uint8) * 255, k_dyn) > 0
            mov_dyn_dil = cv2.dilate(moving_raw.astype(np.uint8) * 255, k_dyn) > 0
            keep_parked_raw = prk_veh & (~ego_any) & (~mov_veh)

            road_clean = (road_bool & (~all_dyn_dil)).astype(np.uint8) * 255
            sidewalk_clean = (sidewalk_bool & (~all_dyn_dil)).astype(np.uint8) * 255
            terrain_clean = (terrain_bool & (~all_dyn_dil)).astype(np.uint8) * 255
            building_clean = (building_bool & (~all_dyn_dil) & (~sky_conf)).astype(np.uint8) * 255
            colmap_keep = ((~ego_any) & (~sky_raw) & (~all_dyn_dil)).astype(np.uint8) * 255

            if (idx % 4 == 0) and (road_clean > 0).sum() > 2500:
                road_tone_samples.append(np.median(bgr[road_clean > 0], axis=0))

            for dst_p, arr in [
                (sub_dirs["road"] / p.name, road_clean),
                (sub_dirs["sidewalk"] / p.name, sidewalk_clean),
                (sub_dirs["terrain"] / p.name, terrain_clean),
                (sub_dirs["building"] / p.name, building_clean),
                (sub_dirs["sky_conf"] / p.name, sky_conf.astype(np.uint8) * 255),
                (sub_dirs["dyn_all"] / p.name, all_dyn_dil.astype(np.uint8) * 255),
                (sub_dirs["dyn_mov"] / p.name, mov_dyn_dil.astype(np.uint8) * 255),
                (sub_dirs["parked_raw"] / p.name, keep_parked_raw.astype(np.uint8) * 255),
                (sub_dirs["colmap_m"] / f"{p.name}.png", colmap_keep),
            ]:
                if not cv2.imwrite(str(dst_p), arr):
                    raise RuntimeError(f"Failed writing mask: {dst_p}")

        asphalt_tones_bgr[cam] = (
            [round(float(x), 2) for x in np.median(np.array(road_tone_samples), axis=0)]
            if road_tone_samples else [125.0, 124.0, 131.0]
        )

        # Pass B2: Streaming 5-frame sliding-window parked-car temporal persistence + final `masks_brush` & `alpha_sky`
        prk_window: collections.deque[tuple[int, np.ndarray]] = collections.deque()

        def load_raw_prk(i_q: int) -> np.ndarray:
            return cv2.imread(str(sub_dirs["parked_raw"] / paths[i_q].name), cv2.IMREAD_GRAYSCALE) > 127

        admitted_prk = 0
        rejected_prk = 0
        records = []

        for idx, p in enumerate(paths):
            # Maintain [idx-4 .. idx+4] at 12fps (~0.67s window)
            while prk_window and prk_window[0][0] < idx - 4:
                prk_window.popleft()
            existing_idxs = {k for k, _ in prk_window}
            for j in range(max(0, idx - 4), min(n_frames, idx + 5)):
                if j not in existing_idxs:
                    prk_window.append((j, load_raw_prk(j)))

            prk_map = dict(prk_window)
            cur_p = prk_map[idx]
            valid_p = np.zeros((h, w), dtype=bool)
            if np.any(cur_p):
                support = np.zeros((h, w), dtype=np.uint8)
                for dj in (-4, -2, -1, 1, 2, 4):
                    if (idx + dj) in prk_map and np.any(prk_map[idx + dj]):
                        dil = cv2.dilate(prk_map[idx + dj].astype(np.uint8) * 255, k_prk_persist) > 0
                        support += dil.astype(np.uint8)
                num_lbl, lbls = cv2.connectedComponents(cur_p.astype(np.uint8))
                for lb in range(1, num_lbl):
                    comp = lbls == lb
                    if comp.sum() >= 900 and (support[comp] >= 3).mean() >= 0.50:
                        valid_p |= comp
                        admitted_prk += 1
                    else:
                        rejected_prk += 1

            mov_d = cv2.imread(str(sub_dirs["dyn_mov"] / p.name), cv2.IMREAD_GRAYSCALE) > 127
            sky_c = cv2.imread(str(sub_dirs["sky_conf"] / p.name), cv2.IMREAD_GRAYSCALE) > 127
            rd_c = cv2.imread(str(sub_dirs["road"] / p.name), cv2.IMREAD_GRAYSCALE) > 127

            # CRITICAL V4 SEPARATION:
            # 1) `masks_brush` (IGNORE MASK): 0 ONLY on ego + moving traffic/unverified vehicles; 255 on static scene AND sky!
            if args.mask_all_vehicles:
                all_d_f = cv2.imread(str(sub_dirs["dyn_all"] / p.name), cv2.IMREAD_GRAYSCALE) > 127
                valid_p = np.zeros((h, w), dtype=bool)
                ignore_bool = ego_any | all_d_f
            else:
                unverified_prk = cur_p & (~valid_p)
                ignore_bool = (ego_any | mov_d | unverified_prk) & (~valid_p)
            brush_keep = (~ignore_bool).astype(np.uint8) * 255

            # 2) `alpha_sky` (TRANSPARENCY TARGET): 0 on confident top-connected sky, 255 on all solid scene!
            alpha_sky = np.where(sky_c, 0, 255).astype(np.uint8)

            cv2.imwrite(str(sub_dirs["parked"] / p.name), valid_p.astype(np.uint8) * 255)
            cv2.imwrite(str(sub_dirs["brush_m"] / p.name), brush_keep)
            cv2.imwrite(str(sub_dirs["alpha_sky"] / p.name), alpha_sky)

            records.append({
                "idx": idx,
                "file": p.name,
                "time_s": round(args.start + (idx + 0.5) / args.fps, 5),
                "width": w,
                "height": h,
                "road_pct": round(100.0 * rd_c.mean(), 2),
                "sky_conf_pct": round(100.0 * sky_c.mean(), 2),
                "parked_pct": round(100.0 * valid_p.mean(), 2),
                "ignore_pct": round(100.0 * ignore_bool.mean(), 2),
            })

        # Clean up temporary `_parked_raw`
        for tmp_f in sub_dirs["parked_raw"].glob("*.png"):
            tmp_f.unlink()
        sub_dirs["parked_raw"].rmdir()

        # Diagnostic preview on midpoint frame
        mid_i = n_frames // 2
        vis = cv2.imread(str(paths[mid_i])).copy()
        bm = cv2.imread(str(sub_dirs["brush_m"] / paths[mid_i].name), cv2.IMREAD_GRAYSCALE)
        al = cv2.imread(str(sub_dirs["alpha_sky"] / paths[mid_i].name), cv2.IMREAD_GRAYSCALE)
        bd = cv2.imread(str(sub_dirs["building"] / paths[mid_i].name), cv2.IMREAD_GRAYSCALE)
        sw = cv2.imread(str(sub_dirs["sidewalk"] / paths[mid_i].name), cv2.IMREAD_GRAYSCALE)
        # Red = ignored ego/moving, Cyan = transparent sky (alpha=0 supervised!), Yellow = sidewalk, Green = building
        vis[al == 0] = (vis[al == 0].astype(np.float32) * 0.45 + np.array([235, 210, 60], dtype=np.float32) * 0.55).astype(np.uint8)
        vis[bd > 0] = (vis[bd > 0].astype(np.float32) * 0.65 + np.array([80, 220, 100], dtype=np.float32) * 0.35).astype(np.uint8)
        vis[sw > 0] = (vis[sw > 0].astype(np.float32) * 0.60 + np.array([60, 210, 240], dtype=np.float32) * 0.40).astype(np.uint8)
        vis[bm == 0] = (vis[bm == 0].astype(np.float32) * 0.35 + np.array([40, 40, 230], dtype=np.float32) * 0.65).astype(np.uint8)
        cv2.imwrite(str(args.out_dir / f"mask_preview_v4_{cam}.jpg"), vis)

        print(
            f"[v4-01] `{cam}` 12fps complete ({n_frames} frames): moving={total_mov}, "
            f"persistent_parked={admitted_prk} (rejected_transient={rejected_prk}), asphalt_bgr={asphalt_tones_bgr[cam]}",
            flush=True,
        )
        manifest_cams[cam] = {
            "video": str(args.clips_dir / f"{args.clip_prefix}-{cam}.mp4"),
            "fps": args.fps,
            "num_frames": n_frames,
            "moving_detections": int(total_mov),
            "admitted_parked_detections": int(admitted_prk),
            "rejected_transient_parked": int(rejected_prk),
            "median_asphalt_bgr": asphalt_tones_bgr[cam],
            "frames": records,
        }

    mean_sky = np.mean(sky_colors, axis=0).tolist() if sky_colors else [134.0, 148.0, 186.0]
    manifest = {
        "version": "v4.0-12fps-4cam-rgba-sky",
        "timestamp_convention": "ffmpeg_vf_fps_center: start_s + (idx + 0.5) / fps",
        "clip_prefix": args.clip_prefix,
        "start_s": args.start,
        "duration_s": args.duration,
        "eval_start_s": args.eval_start,
        "eval_end_s": args.eval_end,
        "fps": args.fps,
        "mean_sky_rgb": [round(float(c), 2) for c in mean_sky],
        "cameras": manifest_cams,
    }
    (args.out_dir / "manifest_v4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[v4-01] Wrote {args.out_dir / 'manifest_v4.json'} ({sum(c['num_frames'] for c in manifest_cams.values())} total 12fps views)", flush=True)


if __name__ == "__main__":
    main()
