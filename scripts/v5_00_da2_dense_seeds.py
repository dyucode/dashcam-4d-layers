#!/usr/bin/env python3
"""
V5.5 Upgrade — Depth Anything V2 Multi-View Verified Dense 3DGS Seed Injector (`v5_00_da2_dense_seeds.py`).

Inspired by `open-dashcam-4d-layers`'s Depth Anything V2 spatial anchoring, adapted specifically for
LiDAR-free pure-vision Surround Dashcam + local Brush V5 pipeline (with zero `transformers` version conflict!):

Pipeline (Codex C3 Verified Spec):
  1. Loads official pure-PyTorch `Depth-Anything-V2` (ViT-Base / ViT-Large) in FP16 on local RTX 4070.
  2. Non-destructively backs up `brush_dataset_v4/sparse/0` -> `sparse/0_sfm_orig`.
  3. On every keyframe (`front`, `left_repeater`, `right_repeater`):
     - Aligns DA2 relative disparity `d` to COLMAP metric inverse-depth `1 / z_sfm` via robust IRLS/RANSAC
       (`1 / z = a * d + b`, enforcing `a > 0`, >= 35 SfM anchors, and median rel error <= 14%).
     - Rejects sky (`alpha < 245`, 7px eroded), dynamic actors (`mask < 245`, 9px eroded), and
       depth-discontinuity silhouettes (high normalized depth gradient -> zero flying veil floaters!).
     - Enforces **Cross-Frame Multi-View Depth Consistency**: back-projects candidate pixels to 3D and
       verifies reprojected depth in adjacent keyframe(s) agrees within `--max-rel-err 0.08` (8%)!
  4. Skips points already within `0.10m` of existing SfM points, voxel-downsamples (`0.12m` metric grid)
     up to `--max-add 250000` crisp surface points (buildings, storefronts, trees, sidewalks), and writes
     the enriched `sparse/0` for `brush_app.exe`!
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from huggingface_hub import hf_hub_download
from scipy.spatial import cKDTree
from tqdm import tqdm


DA2_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384], "repo": "depth-anything/Depth-Anything-V2-Small", "ckpt": "depth_anything_v2_vits.pth"},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768], "repo": "depth-anything/Depth-Anything-V2-Base", "ckpt": "depth_anything_v2_vitb.pth"},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024], "repo": "depth-anything/Depth-Anything-V2-Large", "ckpt": "depth_anything_v2_vitl.pth"},
}


def ensure_da2_model(tools_dir: Path, encoder: str, device: torch.device):
    repo_dir = tools_dir / "Depth-Anything-V2"
    if not (repo_dir / "depth_anything_v2" / "dpt.py").exists():
        print(f"[da2-seed] Cloning official Depth-Anything-V2 into {repo_dir}...", flush=True)
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/DepthAnything/Depth-Anything-V2.git", str(repo_dir)],
            check=True,
        )
    cfg = DA2_CONFIGS[encoder]
    ckpt_dir = repo_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / cfg["ckpt"]
    if not ckpt_path.exists():
        print(f"[da2-seed] Downloading {cfg['repo']}/{cfg['ckpt']}...", flush=True)
        dl = hf_hub_download(repo_id=cfg["repo"], filename=cfg["ckpt"], local_dir=str(ckpt_dir))
        ckpt_path = Path(dl)

    sys.path.insert(0, str(repo_dir))
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(
        encoder=cfg["encoder"],
        features=cfg["features"],
        out_channels=cfg["out_channels"],
    )
    state = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(state)
    model.eval().to(device)
    print(f"[da2-seed] Loaded DepthAnythingV2 ({encoder}) from {ckpt_path.name}", flush=True)
    return model


def fit_robust_inv_depth(disp_samples: np.ndarray, inv_z_samples: np.ndarray):
    """Fit `inv_z = a * disp + b` via RANSAC + IRLS Huber refinement. Returns (a, b, med_rel_err, n_inliers)."""
    valid = np.isfinite(disp_samples) & np.isfinite(inv_z_samples) & (disp_samples > 1e-5) & (inv_z_samples > 1e-5)
    d = disp_samples[valid].astype(np.float64)
    y = inv_z_samples[valid].astype(np.float64)
    if len(d) < 30:
        return None

    rng = np.random.default_rng(42)
    best_inliers = None
    best_cnt = -1
    n = len(d)
    n_trials = min(220, max(60, n))
    idx_all = np.arange(n)
    for _ in range(n_trials):
        pair = rng.choice(idx_all, size=2, replace=False)
        dd = d[pair[1]] - d[pair[0]]
        if abs(dd) < 1e-6:
            continue
        a = (y[pair[1]] - y[pair[0]]) / dd
        if a <= 0.0:
            continue
        b = y[pair[0]] - a * d[pair[0]]
        pred = a * d + b
        ok = (pred > 1e-5) & (np.abs(pred - y) / y < 0.15)
        cnt = int(ok.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = ok

    if best_inliers is None or best_cnt < max(25, int(0.35 * n)):
        return None

    # Weighted least squares (IRLS) on inliers
    di, yi = d[best_inliers], y[best_inliers]
    A = np.column_stack([di, np.ones_like(di)])
    w = np.ones_like(di)
    a_fin, b_fin = 0.0, 0.0
    for _ in range(5):
        Aw = A * w[:, None]
        yw = yi * w
        sol, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        a_fin, b_fin = float(sol[0]), float(sol[1])
        res = np.abs((a_fin * di + b_fin) - yi) / np.maximum(yi, 1e-5)
        w = 1.0 / np.maximum(1.0, res / 0.05)

    if a_fin <= 0.0:
        return None
    pred_all = np.maximum(a_fin * di + b_fin, 1e-6)
    med_rel = float(np.median(np.abs(pred_all - yi) / yi))
    return a_fin, b_fin, med_rel, best_cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True, help="V5 scene dir (e.g. ./work/scene01)")
    ap.add_argument("--tools-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "tools"))
    ap.add_argument("--encoder", type=str, default="vits", choices=["vits", "vitb", "vitl"])
    ap.add_argument("--stride", type=int, default=3, help="Keyframe stride per camera (12fps / 3 = 4fps dense keyframes)")
    ap.add_argument("--pixel-step", type=int, default=6, help="2D grid subsampling step in pixels before voxel filter")
    ap.add_argument("--max-rel-err", type=float, default=0.08, help="Max cross-view depth relative disagreement (8%)")
    ap.add_argument("--voxel-m", type=float, default=0.12, help="Metric voxel deduplication size in meters")
    ap.add_argument("--max-add", type=int, default=260000, help="Max verified DA2 3D seed points to inject")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = args.work_dir / "brush_dataset_v4"
    sp_dir = ds_dir / "sparse" / "0"
    sp_bak = ds_dir / "sparse" / "0_sfm_orig"
    traj_path = args.work_dir / "sfm_fused_v4" / "ground_and_chase.json"

    if not sp_bak.exists():
        print(f"[da2-seed] Backing up original SfM sparse/0 -> {sp_bak}...", flush=True)
        shutil.copytree(sp_dir, sp_bak)
    else:
        print(f"[da2-seed] Reading clean original SfM baseline from {sp_bak}...", flush=True)

    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    u = float(traj["unit_per_meter"])
    z_min_u = 2.4 * u
    z_max_u = 42.0 * u

    rec = pycolmap.Reconstruction(str(sp_bak))
    # Collect clean SfM 3D points (`error <= 2.0`)
    sfm_xyz = []
    sfm_rgb = []
    sfm_err = []
    for p3 in rec.points3D.values():
        if p3.error <= 2.2:
            sfm_xyz.append(p3.xyz)
            sfm_rgb.append(p3.color)
            sfm_err.append(float(p3.error))
    sfm_xyz = np.asarray(sfm_xyz, dtype=np.float32)
    sfm_rgb = np.asarray(sfm_rgb, dtype=np.uint8)
    print(f"[da2-seed] Base SfM anchors: {len(sfm_xyz):,} points (unit_per_meter={u:.4f})", flush=True)

    # Group registered images by camera (`front`, `left_repeater`, `right_repeater` — skip fisheye `back`)
    cam_groups: dict[int, list] = {}
    for im in sorted(rec.images.values(), key=lambda x: x.name):
        if not im.has_pose:
            continue
        if im.name.startswith("back_"):
            continue
        cam_groups.setdefault(im.camera_id, []).append(im)

    model = ensure_da2_model(args.tools_dir, args.encoder, device)
    k_erode_sky = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_erode_dyn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

    # First pass: compute & align metric depth maps for keyframes per camera
    aligned_kf_by_cam: dict[int, list[dict]] = {}
    for cid, imgs in cam_groups.items():
        cam = rec.cameras[cid]
        fx, fy, cx, cy = [float(x) for x in cam.params[:4]]
        kfs = imgs[:: max(1, args.stride)]
        aligned_list = []
        for im in tqdm(kfs, desc=f"DA2 Align cam#{cid}"):
            p_im = ds_dir / "images" / im.name
            if not p_im.exists():
                continue
            raw = cv2.imread(str(p_im), cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            if raw.ndim == 3 and raw.shape[2] == 4:
                bgr = raw[:, :, :3]
                alpha = raw[:, :, 3]
            else:
                bgr = raw
                alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
            p_mk = ds_dir / "masks" / im.name
            mask = cv2.imread(str(p_mk), cv2.IMREAD_GRAYSCALE) if p_mk.exists() else np.full(bgr.shape[:2], 255, dtype=np.uint8)

            H, W = bgr.shape[:2]
            with torch.inference_mode():
                disp = model.infer_image(bgr, input_size=518).astype(np.float32)
            if disp.shape[:2] != (H, W):
                disp = cv2.resize(disp, (W, H), interpolation=cv2.INTER_LINEAR)

            # Project SfM 3D points into this view to anchor metric scale & shift!
            cfw = im.cam_from_world()
            R_cw = cfw.rotation.matrix().astype(np.float32)
            t_cw = cfw.translation.astype(np.float32)
            Xc = (sfm_xyz @ R_cw.T) + t_cw
            zc = Xc[:, 2]
            in_z = (zc > z_min_u * 0.7) & (zc < z_max_u * 1.3)
            Xc_v = Xc[in_z]
            uv_x = np.round(fx * (Xc_v[:, 0] / Xc_v[:, 2]) + cx).astype(np.int32)
            uv_y = np.round(fy * (Xc_v[:, 1] / Xc_v[:, 2]) + cy).astype(np.int32)
            in_img = (uv_x >= 4) & (uv_x < W - 4) & (uv_y >= 4) & (uv_y < H - 4)
            uv_x, uv_y, zv = uv_x[in_img], uv_y[in_img], Xc_v[in_img, 2]

            # Keep only static non-sky pixels for scale/shift fit
            valid_px = (mask[uv_y, uv_x] >= 240) & (alpha[uv_y, uv_x] >= 240)
            if valid_px.sum() < 35:
                continue
            # Z-buffer deduplicate per 8x8 cell (keep nearest SfM point so occluded back-wall points don't skew fit)
            gx_c = uv_x[valid_px] // 8
            gy_c = uv_y[valid_px] // 8
            zv_c = zv[valid_px]
            ux_c, uy_c = uv_x[valid_px], uv_y[valid_px]
            order_z = np.argsort(zv_c)
            cell_ids = gy_c[order_z] * ((W // 8) + 2) + gx_c[order_z]
            _, uniq_idx = np.unique(cell_ids, return_index=True)
            keep_s = order_z[uniq_idx]

            fit = fit_robust_inv_depth(disp[uy_c[keep_s], ux_c[keep_s]], 1.0 / zv_c[keep_s])
            if fit is None:
                continue
            a_fit, b_fit, med_rel, n_inl = fit
            if med_rel > 0.14:
                continue

            inv_z_map = a_fit * disp + b_fit
            z_map = np.where(inv_z_map > (1.0 / (z_max_u * 1.5)), 1.0 / np.maximum(inv_z_map, 1e-6), 0.0).astype(np.float32)

            # Edge rejection mask (suppress depth-discontinuity veils!)
            gx_d = cv2.Sobel(disp, cv2.CV_32F, 1, 0, ksize=3)
            gy_d = cv2.Sobel(disp, cv2.CV_32F, 0, 1, ksize=3)
            grad_rel = np.hypot(gx_d, gy_d) / np.maximum(disp, 1e-4)

            sky_safe = cv2.erode((alpha >= 245).astype(np.uint8) * 255, k_erode_sky) > 0
            dyn_safe = cv2.erode((mask >= 245).astype(np.uint8) * 255, k_erode_dyn) > 0
            good_mask = sky_safe & dyn_safe & (grad_rel < 0.18) & (z_map >= z_min_u) & (z_map <= z_max_u)

            aligned_list.append({
                "name": im.name,
                "R_cw": R_cw,
                "t_cw": t_cw,
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "W": W, "H": H,
                "z_map": z_map,
                "good_mask": good_mask,
                "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                "med_rel": med_rel,
            })
        print(f"[da2-seed] Cam#{cid}: {len(aligned_list)}/{len(kfs)} keyframes passed metric alignment!", flush=True)
        aligned_kf_by_cam[cid] = aligned_list

    # Second pass: Cross-Frame Multi-View Consistency Check -> 3D candidate pool!
    cand_xyz = []
    cand_rgb = []
    step_px = max(2, args.pixel_step)
    for cid, kfs in aligned_kf_by_cam.items():
        if len(kfs) < 2:
            continue
        for i, kf in enumerate(tqdm(kfs, desc=f"Multi-View Verify cam#{cid}")):
            nbrs = []
            if i > 0:
                nbrs.append(kfs[i - 1])
            if i + 1 < len(kfs):
                nbrs.append(kfs[i + 1])
            H, W = kf["H"], kf["W"]
            ys, xs = np.where(kf["good_mask"][::step_px, ::step_px])
            ys = ys * step_px
            xs = xs * step_px
            if len(xs) == 0:
                continue
            z0 = kf["z_map"][ys, xs]
            xc = (xs.astype(np.float32) - kf["cx"]) * z0 / kf["fx"]
            yc = (ys.astype(np.float32) - kf["cy"]) * z0 / kf["fy"]
            pts_c = np.stack([xc, yc, z0], axis=1)
            pts_w = (pts_c - kf["t_cw"]) @ kf["R_cw"]

            verified = np.zeros(len(pts_w), dtype=bool)
            for nb in nbrs:
                Xn = (pts_w @ nb["R_cw"].T) + nb["t_cw"]
                zn = Xn[:, 2]
                ok_z = zn > 1e-3
                ux = np.round(nb["fx"] * (Xn[:, 0] / np.maximum(zn, 1e-4)) + nb["cx"]).astype(np.int32)
                uy = np.round(nb["fy"] * (Xn[:, 1] / np.maximum(zn, 1e-4)) + nb["cy"]).astype(np.int32)
                in_b = ok_z & (ux >= 2) & (ux < nb["W"] - 2) & (uy >= 2) & (uy < nb["H"] - 2)
                idx_b = np.nonzero(in_b)[0]
                if len(idx_b) == 0:
                    continue
                z_nb = nb["z_map"][uy[idx_b], ux[idx_b]]
                g_nb = nb["good_mask"][uy[idx_b], ux[idx_b]]
                rel_diff = np.abs(zn[idx_b] - z_nb) / np.maximum(zn[idx_b], 1e-4)
                verified[idx_b] |= (g_nb & (z_nb > 0) & (rel_diff <= args.max_rel_err))

            if np.any(verified):
                cand_xyz.append(pts_w[verified])
                cand_rgb.append(kf["rgb"][ys[verified], xs[verified]])

    if not cand_xyz:
        raise RuntimeError("No DA2 points passed multi-view verification!")

    all_xyz = np.vstack(cand_xyz).astype(np.float32)
    all_rgb = np.vstack(cand_rgb).astype(np.uint8)
    print(f"[da2-seed] Raw multi-view verified DA2 points: {len(all_xyz):,}", flush=True)

    # Third pass: Voxel deduplication (`args.voxel_m * u`) + skip points already near SfM anchors (`0.10m * u`)!
    vox_u = max(args.voxel_m * u, 1e-4)
    vox_keys = np.floor(all_xyz / vox_u).astype(np.int64)
    # Hash 3D integer voxel coords deterministically
    _, uniq_v = np.unique(vox_keys, axis=0, return_index=True)
    all_xyz = all_xyz[uniq_v]
    all_rgb = all_rgb[uniq_v]

    sfm_tree = cKDTree(sfm_xyz)
    d_nn, _ = sfm_tree.query(all_xyz, k=1, distance_upper_bound=0.10 * u)
    far_from_sfm = ~np.isfinite(d_nn)
    all_xyz = all_xyz[far_from_sfm]
    all_rgb = all_rgb[far_from_sfm]
    print(f"[da2-seed] After {args.voxel_m}m voxel dedup & SfM-gap filter: {len(all_xyz):,} novel surface seeds", flush=True)

    if len(all_xyz) > args.max_add:
        rng = np.random.default_rng(2026)
        sel = rng.choice(len(all_xyz), size=args.max_add, replace=False)
        all_xyz = all_xyz[sel]
        all_rgb = all_rgb[sel]

    # Export enriched COLMAP model (`SfM anchors` + `verified DA2 dense seeds`) into `sparse/0`!
    tmp_txt = ds_dir / "_tmp_da2_colmap_txt"
    shutil.rmtree(tmp_txt, ignore_errors=True)
    tmp_txt.mkdir(parents=True, exist_ok=True)
    rec.write_text(str(tmp_txt))

    pt_file = tmp_txt / "points3D.txt"
    existing_lines = [ln for ln in pt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    max_pid = 0
    for ln in existing_lines:
        if not ln.startswith("#"):
            max_pid = max(max_pid, int(ln.split()[0]))

    extra_lines = []
    for k in range(len(all_xyz)):
        pid = max_pid + 1 + k
        x, y, z = all_xyz[k]
        r, g, b = [int(c) for c in all_rgb[k]]
        extra_lines.append(f"{pid} {x:.8f} {y:.8f} {z:.8f} {r} {g} {b} 0.8500")

    pt_file.write_text("\n".join(existing_lines + extra_lines) + "\n", encoding="utf-8")
    rec_enriched = pycolmap.Reconstruction()
    rec_enriched.read_text(str(tmp_txt))
    shutil.rmtree(sp_dir, ignore_errors=True)
    sp_dir.mkdir(parents=True, exist_ok=True)
    rec_enriched.write_binary(str(sp_dir))
    shutil.rmtree(tmp_txt, ignore_errors=True)

    print(
        f"[da2-seed] SUCCESS! Enriched sparse/0: {len(sfm_xyz):,} SfM + {len(all_xyz):,} DA2 dense seeds "
        f"= {len(rec_enriched.points3D):,} total 3D seeds -> {sp_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
