#!/usr/bin/env python3
"""
V3 Step 2: 4-Camera Rig Calibration, Closed-Form Road-Motion Triad + Sub-Texel Road-Paint NCC
Alignment, Piecewise Smooth Road Elevation Profile `z_road(s)`, and Unified 4-Camera Export.

Architecture:
  1. Reconstructs (or reuses completed) 12fps `front` (`229/229` frames, OPENCV) -> reference metric frame.
  2. Reconstructs each side/rear camera (`left_repeater` OPENCV, `right_repeater` OPENCV, `back` OPENCV_FISHEYE)
     at 6fps (`114` frames each) with `SequentialPairingOptions(overlap=22, quadratic_overlap=True)` and
     forward-motion triangulation settings -> 100% single-track continuity across wide intersections.
  3. Aligns each camera `c` into `front`'s metric coordinate frame with ZERO 1D-line roll degeneracy:
     - Closed-form orthonormal triad `[ex_c (motion), ey_c, n_c (2D semantic road/ground plane normal)] -> [ex, ey, n_up]`
     - Metric scale from synchronized 20-frame travel chord ratios
     - Horizontal translation from 4-Camera Vehicle physical camera lever arms
     - Vertical translation locked directly to `front`'s road surface height across shared longitudinal `s` bins
     - Per-camera orthorectified road-paint Normalized Cross-Correlation (NCC) refinement (`ds, dl, dyaw`)
  4. Fits piecewise smooth longitudinal road elevation spline `z_road(s)` across all 4 cameras.
  5. Exports unified 457-view 4-camera PINHOLE `brush_dataset/` + 571-view `atlas_views.json`.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation as SciRot


def build_undistort_remap(dist_cam: pycolmap.Camera, undist_cam: pycolmap.Camera):
    wu, hu = undist_cam.width, undist_cam.height
    fx_u, fy_u, cx_u, cy_u = [float(x) for x in undist_cam.params[:4]]
    uu, vv = np.meshgrid(np.arange(wu, dtype=np.float64), np.arange(hu, dtype=np.float64))
    xn = (uu - cx_u) / fx_u
    yn = (vv - cy_u) / fy_u

    p = [float(x) for x in dist_cam.params]
    model_name = str(dist_cam.model).upper()

    if "SIMPLE_RADIAL_FISHEYE" in model_name:
        fx_d = fy_d = p[0]
        cx_d, cy_d, k1 = p[1], p[2], p[3]
        r = np.sqrt(xn * xn + yn * yn)
        theta = np.arctan(r)
        theta_d = theta * (1.0 + k1 * theta * theta)
        scale = np.where(r > 1e-8, theta_d / np.maximum(r, 1e-8), 1.0)
        xd, yd = xn * scale, yn * scale
        angle_ok = theta <= math.radians(54.0)
    elif "OPENCV_FISHEYE" in model_name:
        fx_d, fy_d, cx_d, cy_d, k1, k2, k3, k4 = p[:8]
        r = np.sqrt(xn * xn + yn * yn)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2 + k3 * (t2 ** 3) + k4 * (t2 ** 4))
        scale = np.where(r > 1e-8, theta_d / np.maximum(r, 1e-8), 1.0)
        xd = xn * scale
        yd = yn * scale
        angle_ok = theta <= math.radians(54.0)
    elif "OPENCV" in model_name:
        fx_d, fy_d, cx_d, cy_d, k1, k2, p1, p2 = p[:8]
        r2 = xn * xn + yn * yn
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        angle_ok = np.ones_like(xn, dtype=bool)
    elif "SIMPLE_RADIAL" in model_name:
        fx_d = fy_d = p[0]
        cx_d, cy_d, k1 = p[1], p[2], p[3]
        r2 = xn * xn + yn * yn
        radial = 1.0 + k1 * r2
        xd, yd = xn * radial, yn * radial
        angle_ok = np.ones_like(xn, dtype=bool)
    else:
        raise ValueError(f"Unsupported camera model: {dist_cam.model}")

    map_x = (fx_d * xd + cx_d).astype(np.float32)
    map_y = (fy_d * yd + cy_d).astype(np.float32)
    valid_bounds = (
        angle_ok
        & (map_x >= 0.0) & (map_x <= dist_cam.width - 1.0)
        & (map_y >= 0.0) & (map_y <= dist_cam.height - 1.0)
    )
    return map_x, map_y, valid_bounds


def fit_ground_plane_ransac(points: np.ndarray, cam_centers: np.ndarray, iters: int = 1200, inlier_frac_thresh: float = 0.025):
    if len(points) < 15:
        raise RuntimeError(f"Too few ground 3D points ({len(points)}) for plane fit!")
    rng = np.random.default_rng(42)
    center_med = np.median(cam_centers, axis=0)
    scale_est = float(np.median(np.linalg.norm(points - center_med, axis=1)))
    thresh = max(1e-4, inlier_frac_thresh * scale_est * 0.16)

    best_inliers = None
    best_count = -1
    n_pts = len(points)
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -float(np.dot(n, p0))
        inliers = np.abs(points @ n + d) < thresh
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    in_pts = points[best_inliers]
    centroid = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - centroid, full_matrices=False)
    n = vt[-1] / np.linalg.norm(vt[-1])
    d = -float(np.dot(n, centroid))
    if np.median(cam_centers @ n + d) < 0:
        n = -n
        d = -d
    residuals = np.abs(in_pts @ n + d)
    return n, d, best_inliers, residuals


def collect_mask_3d_points(rec: pycolmap.Reconstruction, mask_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    cam_centers = []
    mask_cache = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cfw = im.cam_from_world()
        cam_centers.append(-cfw.rotation.matrix().T @ cfw.translation)

    for p3d in rec.points3D.values():
        if p3d.error > 2.2 or len(p3d.track.elements) < 3:
            continue
        votes = 0
        checked = 0
        for el in p3d.track.elements[:8]:
            im = rec.images[el.image_id]
            nm = Path(im.name.replace("\\", "/")).name
            if nm not in mask_cache:
                mask_cache[nm] = cv2.imread(str(mask_dir / nm), cv2.IMREAD_GRAYSCALE)
            rm = mask_cache[nm]
            if rm is None:
                continue
            xy = im.points2D[el.point2D_idx].xy
            xi, yi = int(round(xy[0])), int(round(xy[1]))
            if 0 <= yi < rm.shape[0] and 0 <= xi < rm.shape[1]:
                checked += 1
                if rm[yi, xi] > 127:
                    votes += 1
        if checked >= 2 and votes >= max(2, int(0.6 * checked)):
            pts.append(p3d.xyz)
    return np.array(pts, dtype=np.float64), np.array(cam_centers, dtype=np.float64)


def rot_around_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def reconstruct_single_camera(
    cam_name: str,
    cam_model: str,
    work_dir: Path,
    cams_dir: Path,
    overlap: int = 22,
    max_features: int = 4500,
    max_undist_size: int = 1380,
    camera_params: str | None = None,
    refine_extra_params: bool = True,
    force_rerun: bool = False,
) -> tuple[pycolmap.Reconstruction, pycolmap.Reconstruction, Path]:
    """Reconstruct (or reuse) a single camera cleanly and remap Brush/road/ground masks."""
    sfm_c = work_dir / f"sfm_{cam_name}"
    sp_c = sfm_c / "sparse"
    undist_c = sfm_c / "undistorted"
    img_dir = cams_dir / cam_name / "images"
    msk_dir = cams_dir / cam_name / "masks_colmap"
    n_expected = len(list(img_dir.glob(f"{cam_name}_*.png")))

    if force_rerun:
        shutil.rmtree(sfm_c, ignore_errors=True)

    if (undist_c / "sparse" / "images.bin").exists() and len(list((undist_c / "sem_ground").glob("*.png"))) >= int(0.90 * n_expected):
        rec_u = pycolmap.Reconstruction(str(undist_c / "sparse"))
        if rec_u.num_reg_images() >= int(0.90 * n_expected):
            best_sub = max([d for d in sp_c.iterdir() if d.is_dir() and (d / "images.bin").exists()], key=lambda d: pycolmap.Reconstruction(str(d)).num_reg_images())
            rec_d = pycolmap.Reconstruction(str(best_sub))
            print(f"[v3-02] Reusing completed `{cam_name}` reconstruction ({rec_u.num_reg_images()}/{n_expected} frames, {rec_u.num_points3D()} pts)", flush=True)
            return rec_d, rec_u, undist_c

    if not (sp_c.exists() and any((d / "images.bin").exists() and pycolmap.Reconstruction(str(d)).num_reg_images() >= int(0.90 * n_expected) for d in sp_c.iterdir() if d.is_dir())):
        shutil.rmtree(sfm_c, ignore_errors=True)
        sfm_c.mkdir(parents=True, exist_ok=True)
        db_c = sfm_c / "database.db"

        print(f"[v3-02] Extracting & matching `{cam_name}` ({n_expected} frames, model={cam_model}, overlap={overlap})...", flush=True)
        ro = pycolmap.ImageReaderOptions()
        ro.mask_path = str(msk_dir)
        ro.camera_model = cam_model
        if camera_params:
            ro.camera_params = camera_params
        eo = pycolmap.FeatureExtractionOptions()
        eo.sift.max_num_features = max_features
        pycolmap.extract_features(
            database_path=str(db_c),
            image_path=str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=ro,
            extraction_options=eo,
        )

        po = pycolmap.SequentialPairingOptions()
        po.overlap = overlap
        po.quadratic_overlap = True
        pycolmap.match_sequential(database_path=str(db_c), pairing_options=po)

        sp_c.mkdir(parents=True, exist_ok=True)
        mo = pycolmap.IncrementalPipelineOptions()
        mo.ba_refine_principal_point = False
        mo.ba_refine_extra_params = refine_extra_params
        mo.ba_global_frames_ratio = 1.22
        mo.ba_global_points_ratio = 1.22
        mo.mapper.init_min_tri_angle = 3.5
        mo.mapper.init_max_forward_motion = 0.999
        mo.mapper.filter_min_tri_angle = 0.8
        pycolmap.incremental_mapping(database_path=str(db_c), image_path=str(img_dir), output_path=str(sp_c), options=mo)

    best_sub = max([d for d in sp_c.iterdir() if d.is_dir() and (d / "images.bin").exists()], key=lambda d: pycolmap.Reconstruction(str(d)).num_reg_images())
    rec_d = pycolmap.Reconstruction(str(best_sub))
    print(f"[v3-02] `{cam_name}` registered: {rec_d.num_reg_images()}/{n_expected} frames ({rec_d.num_points3D()} 3D points)", flush=True)

    shutil.rmtree(undist_c, ignore_errors=True)
    uo = pycolmap.UndistortCameraOptions()
    uo.max_image_size = max_undist_size
    uo.blank_pixels = 0.0
    pycolmap.undistort_images(output_path=str(undist_c), input_path=str(best_sub), image_path=str(img_dir), undistort_options=uo)
    rec_u = pycolmap.Reconstruction(str(undist_c / "sparse"))

    # Note: if `sfm_rear` previously had subfolder prefix `left_repeater/left_repeater_XXXX.png`, flatten if needed
    dcam = next(iter(rec_d.cameras.values()))
    ucam = next(iter(rec_u.cameras.values()))
    mx, my, vb = build_undistort_remap(dcam, ucam)
    for sub_out in ("masks", "sem_road", "sem_ground"):
        (undist_c / sub_out).mkdir(parents=True, exist_ok=True)

    for im in rec_u.images.values():
        nm = Path(im.name.replace("\\", "/")).name
        # Ensure undistorted image is directly at undist_c/images/<nm>
        nested_im = undist_c / "images" / im.name.replace("\\", "/")
        flat_im = undist_c / "images" / nm
        if nested_im.exists() and nested_im != flat_im:
            shutil.copy2(nested_im, flat_im)

        for src_dir, dst_sub in [
            (cams_dir / cam_name / "masks_brush", "masks"),
            (cams_dir / cam_name / "sem" / "road", "sem_road"),
            (cams_dir / cam_name / "sem" / "ground", "sem_ground"),
        ]:
            m_src = cv2.imread(str(src_dir / nm), cv2.IMREAD_GRAYSCALE)
            m_rem = cv2.remap(m_src, mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m_rem = np.where((m_rem > 127) & vb, 255, 0).astype(np.uint8)
            cv2.imwrite(str(undist_c / dst_sub / nm), m_rem)

    return rec_d, rec_u, undist_c


def quick_road_highpass_map(views: list[dict], origin: np.ndarray, ex: np.ndarray, ey: np.ndarray, u: float, s_min: float, s_max: float, l_min: float, l_max: float, res_m: float = 0.06):
    W = int(round((s_max - s_min) / res_m))
    H = int(round((l_max - l_min) / res_m))
    s_grid = (s_min + (np.arange(W, dtype=np.float32) + 0.5) * res_m)
    l_grid = (l_min + (np.arange(H, dtype=np.float32) + 0.5) * res_m)

    acc = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    ex_u = (ex * u).astype(np.float32)
    ey_u = (ey * u).astype(np.float32)
    orig_f = origin.astype(np.float32)

    for v in views:
        R = v["R_cw"].astype(np.float32)
        t = v["t_cw"].astype(np.float32)
        C = -R.T @ t
        fx, fy, cx, cy = v["intr"]
        iw, ih = v["size"]

        c_s = float(np.dot((C - orig_f) / u, ex))
        s_lo = max(0, int((c_s - 28.0 - s_min) / res_m))
        s_hi = min(W, int((c_s + 28.0 - s_min) / res_m))
        if s_hi <= s_lo:
            continue

        p0 = R @ orig_f + t
        vx = R @ ex_u
        vy = R @ ey_u
        ss = s_grid[s_lo:s_hi][None, :]
        ll = l_grid[:, None]

        px = p0[0] + ss * vx[0] + ll * vy[0]
        py = p0[1] + ss * vx[1] + ll * vy[1]
        pz = p0[2] + ss * vx[2] + ll * vy[2]
        zm = pz / float(u)
        ok = (zm >= 2.0) & (zm <= 26.0)
        if not np.any(ok):
            continue

        inv_z = np.where(ok, 1.0 / np.maximum(pz, 1e-6), 0.0)
        uu = fx * px * inv_z + cx
        vv = fy * py * inv_z + cy
        ok &= (uu >= 2.0) & (uu <= iw - 3.0) & (vv >= 2.0) & (vv <= ih - 3.0)
        if not np.any(ok):
            continue

        gray = cv2.imread(str(v["img_path"]), cv2.IMREAD_GRAYSCALE)
        m_rd = cv2.imread(str(v["ground_path"]), cv2.IMREAD_GRAYSCALE)  # road + curb edge for crisp alignment!
        m_kp = cv2.imread(str(v["mask_path"]), cv2.IMREAD_GRAYSCALE)
        hp_img = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (31, 31), 8.0)

        ys, xs = np.nonzero(ok)
        ui = np.round(uu[ys, xs]).astype(np.int32)
        vi = np.round(vv[ys, xs]).astype(np.int32)
        valid_px = (m_rd[vi, ui] > 127) & (m_kp[vi, ui] > 127)
        if not np.any(valid_px):
            continue

        ys = ys[valid_px]
        xs = xs[valid_px] + s_lo
        ui = ui[valid_px]
        vi = vi[valid_px]
        w = 1.0 / ((zm[ys, xs - s_lo] + 2.0) ** 1.4)
        acc[ys, xs] += hp_img[vi, ui] * w
        wsum[ys, xs] += w

    valid_map = wsum > 1e-4
    out = np.zeros((H, W), dtype=np.float32)
    out[valid_map] = np.clip(acc[valid_map] / wsum[valid_map], -45.0, 65.0)
    return out, valid_map.astype(np.float32)


def align_aux_camera_to_front(
    cam_name: str,
    rec_c: pycolmap.Reconstruction,
    undist_c: Path,
    lever_arm_m: tuple[float, float, float],
    manifest: dict,
    times_f: np.ndarray,
    pos_f: np.ndarray,
    fwd_f: np.ndarray,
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
    res_ncc: float = 0.06,
):
    """
    Closed-form Orthonormal Road-Motion Triad + Scale + Road-Height + Road-Paint NCC alignment
    with ZERO 1D-trajectory roll degeneracy!
    """
    start_s = float(manifest["start_s"])
    fps_c = float(manifest["cameras"][cam_name]["fps"])
    t_map = {r["file"]: start_s + (int(r["idx"]) + 0.5) / fps_c for r in manifest["cameras"][cam_name]["frames"]}

    reg_items = []
    for im in rec_c.images.values():
        if not im.has_pose:
            continue
        nm = Path(im.name.replace("\\", "/")).name
        if nm not in t_map:
            continue
        t_c = t_map[nm]
        if t_c < times_f[0] or t_c > times_f[-1]:
            continue
        cfw = im.cam_from_world()
        R_r = cfw.rotation.matrix()
        t_r = cfw.translation
        C_r = -R_r.T @ t_r

        C_f = np.array([np.interp(t_c, times_f, pos_f[:, k]) for k in range(3)])
        F_i = np.array([np.interp(t_c, times_f, fwd_f[:, k]) for k in range(3)])
        F_i /= np.linalg.norm(F_i) + 1e-9
        L_i = np.cross(n_up, F_i)
        L_i /= np.linalg.norm(L_i) + 1e-9
        dx_m, dy_m, dz_m = lever_arm_m
        C_exp = C_f + u * (dx_m * F_i + dy_m * L_i + dz_m * n_up)
        reg_items.append((t_c, nm, C_r, C_exp, R_r, t_r, im))

    reg_items.sort(key=lambda x: x[0])
    src_C = np.array([x[2] for x in reg_items], dtype=np.float64)
    dst_C = np.array([x[3] for x in reg_items], dtype=np.float64)

    # 1. Fit 2D ground/road plane normal `n_c` in `rec_c` (locks BOTH pitch and roll!)
    road_pts_c, cam_centers_c = collect_mask_3d_points(rec_c, undist_c / "sem_road")
    if len(road_pts_c) < 60:
        road_pts_c, cam_centers_c = collect_mask_3d_points(rec_c, undist_c / "sem_ground")
    n_c, _, inl_c, res_c = fit_ground_plane_ransac(road_pts_c, cam_centers_c)

    # 2. Compute forward travel direction `ex_c` in `rec_c` orthogonal to `n_c`
    motion_c = src_C[-1] - src_C[0]
    ex_c = motion_c - np.dot(motion_c, n_c) * n_c
    ex_c /= np.linalg.norm(ex_c) + 1e-9
    ey_c = np.cross(n_c, ex_c)
    ey_c /= np.linalg.norm(ey_c) + 1e-9

    # Target forward travel direction `ex_dst` of expected lever-arm trajectory orthogonal to `n_up`
    motion_dst = dst_C[-1] - dst_C[0]
    ex_dst = motion_dst - np.dot(motion_dst, n_up) * n_up
    ex_dst /= np.linalg.norm(ex_dst) + 1e-9
    ey_dst = np.cross(n_up, ex_dst)
    ey_dst /= np.linalg.norm(ey_dst) + 1e-9

    # Unique right-handed 3D rotation R_init (det = +1, zero roll ambiguity!)
    B_src = np.column_stack([ex_c, ey_c, n_c])
    B_dst = np.column_stack([ex_dst, ey_dst, n_up])
    R_init = B_dst @ B_src.T

    # 3. Robust scale from 18-frame (~3.0s) travel chord ratios
    step_k = min(18, len(src_C) // 3)
    d_src = np.linalg.norm(src_C[step_k:] - src_C[:-step_k], axis=1)
    d_dst = np.linalg.norm(dst_C[step_k:] - dst_C[:-step_k], axis=1)
    valid_ch = d_src > 1e-4
    s_init = float(np.median(d_dst[valid_ch] / d_src[valid_ch]))

    #Refine yaw slightly around `n_up` by matching 2D horizontal trajectory `(src -> dst)`
    mapped_C0 = s_init * (src_C @ R_init.T)
    c_s2d = np.column_stack([(mapped_C0 - mapped_C0.mean(0)) @ ex, (mapped_C0 - mapped_C0.mean(0)) @ ey])
    c_d2d = np.column_stack([(dst_C - dst_C.mean(0)) @ ex, (dst_C - dst_C.mean(0)) @ ey])
    yaw_err = math.atan2(
        float(np.sum(c_s2d[:, 0] * c_d2d[:, 1] - c_s2d[:, 1] * c_d2d[:, 0])),
        float(np.sum(c_s2d[:, 0] * c_d2d[:, 0] + c_s2d[:, 1] * c_d2d[:, 1])),
    )
    R_init = rot_around_axis(n_up, yaw_err) @ R_init

    # 4. Initial translation from median lever-arm trajectory + exact road-surface vertical lock
    t_init = np.median(dst_C - s_init * (src_C @ R_init.T), axis=0)

    pts_c_in = s_init * (road_pts_c[inl_c] @ R_init.T) + t_init
    sf = ((pts_f_road - origin_ref) / u) @ ex
    hf = ((pts_f_road - origin_ref) / u) @ n_up
    sc = ((pts_c_in - origin_ref) / u) @ ex
    hc = ((pts_c_in - origin_ref) / u) @ n_up

    dz_bins = []
    for sb in np.arange(max(sf.min(), sc.min()), min(sf.max(), sc.max()), 10.0):
        mf = (sf >= sb) & (sf < sb + 10.0)
        mc = (sc >= sb) & (sc < sb + 10.0)
        if mf.sum() >= 6 and mc.sum() >= 6:
            dz_bins.append(float(np.median(hf[mf]) - np.median(hc[mc])))
    if dz_bins:
        dz_m = float(np.median(dz_bins))
        t_init = t_init + (dz_m * u) * n_up

    traj_err_cm = float(np.median(np.linalg.norm(s_init * (src_C @ R_init.T) + t_init - dst_C, axis=1) / u) * 100.0)

    # 5. Coarse-to-fine orthorectified road/curb high-pass NCC refinement against `front`
    ucam = next(iter(rec_c.cameras.values()))
    intr_c = [float(x) for x in ucam.params[:4]]
    sz_c = (ucam.width, ucam.height)

    ncc_views = []
    for _, nm, _, _, R_r, t_r, _ in reg_items[::2]:
        R_f = R_r @ R_init.T
        t_f = s_init * t_r - R_f @ t_init
        ncc_views.append({
            "R_cw": R_f, "t_cw": t_f, "intr": intr_c, "size": sz_c,
            "img_path": undist_c / "images" / nm,
            "ground_path": undist_c / "sem_ground" / nm,
            "mask_path": undist_c / "masks" / nm,
        })

    hp_c, vm_c = quick_road_highpass_map(ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)
    H_n, W_n = hp_front.shape

    def eval_warp_ncc(dyaw_deg: float, ds_m: float, dl_m: float) -> float:
        M = cv2.getRotationMatrix2D((W_n * 0.5, H_n * 0.5), -dyaw_deg, 1.0)
        M[0, 2] += ds_m / res_ncc
        M[1, 2] += dl_m / res_ncc
        rw = cv2.warpAffine(hp_c, M, (W_n, H_n), flags=cv2.INTER_LINEAR, borderValue=0.0)
        mw = cv2.warpAffine(vm_c, M, (W_n, H_n), flags=cv2.INTER_NEAREST, borderValue=0.0)
        ov = (vm_front > 0.5) & (mw > 0.5)
        paint = ov & ((np.abs(hp_front) > 3.5) | (np.abs(rw) > 3.5))
        if paint.sum() < 1000:
            return -1.0
        a = hp_front[paint] - hp_front[paint].mean()
        b = rw[paint] - rw[paint].mean()
        return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9))

    ncc_zero = eval_warp_ncc(0.0, 0.0, 0.0)
    best_ncc = ncc_zero
    best_p = (0.0, 0.0, 0.0)
    for dyaw in np.linspace(-2.0, 2.0, 17):
        for ds in np.linspace(-3.60, 3.60, 49):
            for dl in np.linspace(-1.50, 1.50, 21):
                sc_v = eval_warp_ncc(float(dyaw), float(ds), float(dl))
                if sc_v > best_ncc:
                    best_ncc = sc_v
                    best_p = (float(ds), float(dl), float(dyaw))

    ds0, dl0, dy0 = best_p
    for dyaw in np.linspace(dy0 - 0.30, dy0 + 0.30, 13):
        for ds in np.linspace(ds0 - 0.24, ds0 + 0.24, 17):
            for dl in np.linspace(dl0 - 0.24, dl0 + 0.24, 17):
                sc_v = eval_warp_ncc(float(dyaw), float(ds), float(dl))
                if sc_v > best_ncc:
                    best_ncc = sc_v
                    best_p = (float(ds), float(dl), float(dyaw))

    ds_opt, dl_opt, dyaw_opt = best_p
    if best_ncc > max(0.10, ncc_zero + 0.008):
        s_mid = 0.5 * (s_ncc_min + s_ncc_max)
        l_mid = 0.5 * (l_ncc_min + l_ncc_max)
        pivot_w = origin_ref + (s_mid * u) * ex + (l_mid * u) * ey
        R_yaw = rot_around_axis(n_up, math.radians(dyaw_opt))
        R_fin = R_yaw @ R_init
        t_fin = R_yaw @ (t_init - pivot_w) + pivot_w + (ds_opt * u) * ex + (dl_opt * u) * ey
    else:
        R_fin, t_fin = R_init, t_init
        ds_opt = dl_opt = dyaw_opt = 0.0

    print(
        f"[v3-02] `{cam_name}` aligned ({len(reg_items)} frames): traj_err={traj_err_cm:.1f}cm | "
        f"NCC {ncc_zero:.4f}->{best_ncc:.4f} (ds={ds_opt*100:+.1f}cm, dl={dl_opt*100:+.1f}cm, dyaw={dyaw_opt:+.2f}deg)",
        flush=True,
    )
    aligned_road_pts = s_init * (road_pts_c[inl_c] @ R_fin.T) + t_fin
    return {
        "s": s_init,
        "R": R_fin,
        "t": t_fin,
        "reg_items": reg_items,
        "aligned_road_pts": aligned_road_pts,
        "stats": {
            "registered": len(reg_items),
            "traj_err_cm": round(traj_err_cm, 2),
            "ncc_before": round(float(ncc_zero), 4),
            "ncc_after": round(float(best_ncc), 4),
            "ds_cm": round(float(ds_opt * 100.0), 2),
            "dl_cm": round(float(dl_opt * 100.0), 2),
            "dyaw_deg": round(float(dyaw_opt), 3),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--front-height-m", type=float, default=1.35)
    ap.add_argument("--out-fps", type=float, default=12.0)
    args = ap.parse_args()

    manifest = json.loads((args.work_dir / "manifest_v3.json").read_text(encoding="utf-8"))
    cams_dir = args.work_dir / "cameras"

    # Migrate completed `left_repeater` (114/114) from `sfm_rear/sparse/1` if `sfm_left_repeater` doesn't exist yet!
    old_rear_sp1 = args.work_dir / "sfm_rear" / "sparse" / "1"
    new_left_sp0 = args.work_dir / "sfm_left_repeater" / "sparse" / "0"
    if old_rear_sp1.exists() and not new_left_sp0.exists():
        r_chk = pycolmap.Reconstruction(str(old_rear_sp1))
        if r_chk.num_reg_images() >= 110:
            print("[v3-02] Migrating already-completed 114/114 `left_repeater` sparse model from sfm_rear/sparse/1...", flush=True)
            new_left_sp0.mkdir(parents=True, exist_ok=True)
            # Rewrite image names without `left_repeater/` prefix so undistort_images writes flat filenames
            txt_m = args.work_dir / "sfm_left_repeater" / "_tmp_txt"
            txt_m.mkdir(parents=True, exist_ok=True)
            r_chk.write_text(str(txt_m))
            im_txt = (txt_m / "images.txt").read_text(encoding="utf-8").replace("left_repeater/left_repeater_", "left_repeater_")
            (txt_m / "images.txt").write_text(im_txt, encoding="utf-8")
            r_clean = pycolmap.Reconstruction()
            r_clean.read_text(str(txt_m))
            r_clean.write_binary(str(new_left_sp0))
            shutil.rmtree(txt_m, ignore_errors=True)

    # 1. Reconstruct / reuse all 4 cameras cleanly (using twin repeater prior for right_repeater and SIMPLE_RADIAL_FISHEYE for back!)
    rec_fd, rec_front, undist_front = reconstruct_single_camera("front", "OPENCV", args.work_dir, cams_dir, overlap=14, max_features=5500, max_undist_size=1400)
    rec_ld, rec_left, undist_left = reconstruct_single_camera("left_repeater", "OPENCV", args.work_dir, cams_dir, overlap=22, max_features=4500, max_undist_size=1360)
    rec_rd, rec_right, undist_right = reconstruct_single_camera(
        "right_repeater", "OPENCV", args.work_dir, cams_dir, overlap=26, max_features=5000, max_undist_size=1360,
        camera_params="1015.0,1015.0,640.0,480.0,-0.35,0.11,0.0,0.0", refine_extra_params=False, force_rerun=False,
    )
    rec_bd, rec_back, undist_back = reconstruct_single_camera(
        "back", "SIMPLE_RADIAL_FISHEYE", args.work_dir, cams_dir, overlap=24, max_features=5000, max_undist_size=1320,
        camera_params="505.0,640.0,480.0,-0.025", refine_extra_params=True, force_rerun=False,
    )

    # 2. Fit `front` metric ground plane
    road_pts_f, cam_centers_f = collect_mask_3d_points(rec_front, undist_front / "sem_road")
    n_up, d_plane, inliers_f, res_f = fit_ground_plane_ransac(road_pts_f, cam_centers_f)
    u = float(np.median(cam_centers_f @ n_up + d_plane)) / args.front_height_m
    pts_f_road = road_pts_f[inliers_f]

    start_s = float(manifest["start_s"])
    fps_f = float(manifest["cameras"]["front"]["fps"])
    front_time_map = {r["file"]: (start_s + (int(r["idx"]) + 0.5) / fps_f, r["is_6fps_sync"]) for r in manifest["cameras"]["front"]["frames"]}

    front_reg = []
    for im in rec_front.images.values():
        if not im.has_pose:
            continue
        nm = Path(im.name.replace("\\", "/")).name
        t_s, is_6 = front_time_map[nm]
        cfw = im.cam_from_world()
        R = cfw.rotation.matrix()
        t = cfw.translation
        C = -R.T @ t
        fwd_c = R.T @ np.array([0.0, 0.0, 1.0])
        front_reg.append((t_s, is_6, nm, C, fwd_c, R, t, im))
    front_reg.sort(key=lambda x: x[0])

    times_f = np.array([x[0] for x in front_reg], dtype=np.float64)
    pos_f = np.array([x[3] for x in front_reg], dtype=np.float64)
    fwds_c_f = np.array([x[4] for x in front_reg], dtype=np.float64)

    vel_f = np.gradient(pos_f, times_f, axis=0)
    vel_h_f = vel_f - np.outer(vel_f @ n_up, n_up)
    spd_f_mps = np.linalg.norm(vel_h_f, axis=1) / u
    fwd_f = np.array([
        (vel_h_f[i] if spd_f_mps[i] > 1.5 else (fwds_c_f[i] - np.dot(fwds_c_f[i], n_up) * n_up))
        for i in range(len(front_reg))
    ])
    fwd_f /= np.linalg.norm(fwd_f, axis=1, keepdims=True) + 1e-9

    ex = fwd_f[len(fwd_f) // 2].copy()
    ex -= np.dot(ex, n_up) * n_up
    ex /= np.linalg.norm(ex) + 1e-9
    ey = np.cross(n_up, ex)
    ey /= np.linalg.norm(ey) + 1e-9
    origin_ref = pos_f[0] - (np.dot(pos_f[0], n_up) + d_plane) * n_up

    # Build `front` high-pass ground/road reference map for sub-texel 4-camera NCC
    s_path = ((pos_f - origin_ref) / u) @ ex
    l_path = ((pos_f - origin_ref) / u) @ ey
    s_ncc_min, s_ncc_max = float(np.floor(s_path.min() + 8.0)), float(np.ceil(s_path.max() - 4.0))
    l_ncc_min, l_ncc_max = float(np.floor(l_path.min() - 12.0)), float(np.ceil(l_path.max() + 12.0))
    res_ncc = 0.06

    undist_cam_f = next(iter(rec_front.cameras.values()))
    intr_uf = [float(x) for x in undist_cam_f.params[:4]]
    front_ncc_views = [
        {
            "R_cw": item[5], "t_cw": item[6], "intr": intr_uf, "size": (undist_cam_f.width, undist_cam_f.height),
            "img_path": undist_front / "images" / item[2],
            "ground_path": undist_front / "sem_ground" / item[2],
            "mask_path": undist_front / "masks" / item[2],
        }
        for item in front_reg[::2]
    ]
    hp_front, vm_front = quick_road_highpass_map(front_ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)

    # 3. Align `left_repeater`, `right_repeater`, and `back` into `front` metric frame
    aux_specs = [
        ("left_repeater", rec_left, undist_left, (0.55, +0.96, -0.43)),
        ("right_repeater", rec_right, undist_right, (0.55, -0.96, -0.43)),
        ("back", rec_back, undist_back, (-2.65, 0.00, -0.31)),
    ]
    aligned_aux = {}
    for cname, r_aux, u_aux, l_arm in aux_specs:
        aligned_aux[cname] = align_aux_camera_to_front(
            cname, r_aux, u_aux, l_arm, manifest, times_f, pos_f, fwd_f,
            origin_ref, ex, ey, n_up, u, pts_f_road, hp_front, vm_front,
            s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_ncc=res_ncc,
        )

    # Save 4-camera road-paint NCC alignment overlay (Green = Front, Red = Fused Aux Cameras, Yellow = Overlap!)
    fused_dir = args.work_dir / "sfm_fused"
    fused_dir.mkdir(parents=True, exist_ok=True)
    aux_all_ncc_views = []
    for cname, r_aux, u_aux, _ in aux_specs:
        al = aligned_aux[cname]
        uc = next(iter(r_aux.cameras.values()))
        intr_c = [float(x) for x in uc.params[:4]]
        for _, nm, _, _, R_r, t_r, _ in al["reg_items"][::2]:
            R_f = R_r @ al["R"].T
            t_f = al["s"] * t_r - R_f @ al["t"]
            aux_all_ncc_views.append({
                "R_cw": R_f, "t_cw": t_f, "intr": intr_c, "size": (uc.width, uc.height),
                "img_path": u_aux / "images" / nm,
                "ground_path": u_aux / "sem_ground" / nm,
                "mask_path": u_aux / "masks" / nm,
            })
    hp_aux_fin, _ = quick_road_highpass_map(aux_all_ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)
    vis_align = np.zeros((*hp_front.shape, 3), dtype=np.uint8)
    vis_align[:, :, 1] = np.clip((hp_front + 25.0) * 4.0, 0, 255).astype(np.uint8)
    vis_align[:, :, 2] = np.clip((hp_aux_fin + 25.0) * 4.0, 0, 255).astype(np.uint8)
    vis_align[:, :, 0] = np.clip((hp_front + 25.0) * 1.8, 0, 255).astype(np.uint8)
    cv2.imwrite(str(fused_dir / "road_paint_alignment_4cam.jpg"), vis_align)

    # 4. Piecewise smooth longitudinal road elevation spline `z_road(s)` across ALL 4 cameras
    s_obs = list(((pts_f_road - origin_ref) / u) @ ex)
    z_obs = list(((pts_f_road - origin_ref) / u) @ n_up)
    for cname in aligned_aux:
        pr = aligned_aux[cname]["aligned_road_pts"]
        s_obs.extend(((pr - origin_ref) / u) @ ex)
        z_obs.extend(((pr - origin_ref) / u) @ n_up)
    s_cam = ((pos_f - origin_ref) / u) @ ex
    z_cam_gnd = (((pos_f - origin_ref) / u) @ n_up) - args.front_height_m
    s_obs.extend(s_cam)
    z_obs.extend(z_cam_gnd)
    s_obs = np.array(s_obs, dtype=np.float64)
    z_obs = np.array(z_obs, dtype=np.float64)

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

    if len(bin_s) >= 3:
        raw_prof_z = np.interp(prof_s, np.array(bin_s), np.array(bin_z))
        ds_step = float(prof_s[1] - prof_s[0])
        k_half = max(3, int(round(24.0 / ds_step)))
        kx = np.arange(-k_half, k_half + 1, dtype=np.float64) * ds_step
        kw = np.exp(-0.5 * (kx / 9.5) ** 2)
        kw /= kw.sum()
        prof_z = np.convolve(np.pad(raw_prof_z, (k_half, k_half), mode="edge"), kw, mode="valid")
    else:
        prof_z = np.zeros_like(prof_s)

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

        w_h = np.exp(-0.5 * ((times_f - (t_q + 0.05)) / 0.25) ** 2)
        w_h /= w_h.sum() + 1e-12
        yaw = float(np.sum(w_h * yaws_raw))
        F = math.cos(yaw) * ex + math.sin(yaw) * ey
        F /= np.linalg.norm(F) + 1e-9

        dz_ds = float((eval_z_road_m(s_q + 2.5) - eval_z_road_m(s_q - 2.5)) / 5.0)
        F_3d = F + dz_ds * n_up
        F_3d /= np.linalg.norm(F_3d) + 1e-9

        w_v = np.exp(-0.5 * ((times_f - t_q) / 0.6) ** 2)
        w_v /= w_v.sum() + 1e-12
        spd = float(np.sum(w_v * spd_f_mps))
        return ego_g, F, F_3d, spd

    path_samples = []
    for t_p in np.linspace(times_f[0], times_f[-1], 320):
        eg, ef, ef3, _ = eval_smooth_at(float(t_p))
        path_samples.append({"t": round(float(t_p), 4), "pos": eg.tolist(), "fwd": ef.tolist(), "fwd_3d": ef3.tolist()})

    n_out = int(round((eval_end - eval_start) * out_fps))
    elev_rad = math.radians(16.9)
    pitch_down_rad = math.radians(11.6)
    chase_frames = []
    for k in range(n_out):
        t_q = eval_start + k / out_fps
        ego_g, F, F_3d, spd = eval_smooth_at(t_q)
        pivot = ego_g + (1.45 * u) * F_3d + (0.80 * u) * n_up
        D = 16.2 * (1.0 + 0.004 * min(spd, 25.0)) * u
        chase_pos = pivot - D * math.cos(elev_rad) * F + D * math.sin(elev_rad) * n_up
        look_dir = math.cos(pitch_down_rad) * F - math.sin(pitch_down_rad) * n_up
        look_dir /= np.linalg.norm(look_dir) + 1e-9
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

    # 6. Export unified 4-camera Brush dataset & 571-view Atlas manifest
    brush_dir = args.work_dir / "brush_dataset"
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

    cam_lines = [f"1 PINHOLE {undist_cam_f.width} {undist_cam_f.height} {intr_uf[0]:.8f} {intr_uf[1]:.8f} {intr_uf[2]:.8f} {intr_uf[3]:.8f}"]
    img_lines = []
    pt_lines = []
    atlas_views = []
    next_img_id = 1

    for t_s, is_6, nm, _, _, R_cw, t_cw, _ in front_reg:
        atlas_views.append({
            "cam": "front", "name": nm, "time_s": float(t_s),
            "width": undist_cam_f.width, "height": undist_cam_f.height, "intr": intr_uf,
            "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(),
            "img_path": str(undist_front / "images" / nm),
            "mask_path": str(undist_front / "masks" / nm),
            "road_path": str(undist_front / "sem_road" / nm),
            "ground_path": str(undist_front / "sem_ground" / nm),
        })
        if is_6:
            shutil.copy2(undist_front / "images" / nm, brush_dir / "images" / nm)
            shutil.copy2(undist_front / "masks" / nm, brush_dir / "masks" / nm)
            qw, qx, qy, qz = r_to_q(R_cw)
            img_lines.append(f"{next_img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_cw[0]:.10f} {t_cw[1]:.10f} {t_cw[2]:.10f} 1 {nm}\n")
            next_img_id += 1

    pts_added = 0
    for p3d in rec_front.points3D.values():
        if p3d.error <= 2.2 and len(p3d.track.elements) >= 3:
            pts_added += 1
            xyz, col = p3d.xyz, [int(c) for c in p3d.color]
            pt_lines.append(f"{pts_added} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {col[0]} {col[1]} {col[2]} {float(p3d.error):.4f}")

    for cid_idx, (cname, r_aux, u_aux, _) in enumerate(aux_specs, start=2):
        al = aligned_aux[cname]
        uc = next(iter(r_aux.cameras.values()))
        ic = [float(x) for x in uc.params[:4]]
        cam_lines.append(f"{cid_idx} PINHOLE {uc.width} {uc.height} {ic[0]:.8f} {ic[1]:.8f} {ic[2]:.8f} {ic[3]:.8f}")

        for t_c, nm, _, _, R_r, t_r, _ in al["reg_items"]:
            R_f = R_r @ al["R"].T
            t_f = al["s"] * t_r - R_f @ al["t"]
            atlas_views.append({
                "cam": cname, "name": nm, "time_s": float(t_c),
                "width": uc.width, "height": uc.height, "intr": ic,
                "R_cw": R_f.tolist(), "t_cw": t_f.tolist(),
                "img_path": str(u_aux / "images" / nm),
                "mask_path": str(u_aux / "masks" / nm),
                "road_path": str(u_aux / "sem_road" / nm),
                "ground_path": str(u_aux / "sem_ground" / nm),
            })
            shutil.copy2(u_aux / "images" / nm, brush_dir / "images" / nm)
            shutil.copy2(u_aux / "masks" / nm, brush_dir / "masks" / nm)
            qw, qx, qy, qz = r_to_q(R_f)
            img_lines.append(f"{next_img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_f[0]:.10f} {t_f[1]:.10f} {t_f[2]:.10f} {cid_idx} {nm}\n")
            next_img_id += 1

        for p3d in r_aux.points3D.values():
            if p3d.error <= 2.2 and len(p3d.track.elements) >= 3:
                pts_added += 1
                xyz = al["s"] * (al["R"] @ p3d.xyz) + al["t"]
                col = [int(c) for c in p3d.color]
                pt_lines.append(f"{pts_added} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {col[0]} {col[1]} {col[2]} {float(p3d.error):.4f}")

    (txt_tmp / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")
    (txt_tmp / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")
    (txt_tmp / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

    rec_fused = pycolmap.Reconstruction()
    rec_fused.read_text(str(txt_tmp))
    rec_fused.write_binary(str(brush_dir / "sparse" / "0"))
    shutil.rmtree(txt_tmp, ignore_errors=True)

    accum_len_m = float(np.sum(np.linalg.norm(np.diff(ego_ground_raw, axis=0), axis=1)) / u)
    out_meta = {
        "version": "v3.0-4cam",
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
        "alignment": {
            "front_registered_12fps": len(front_reg),
            "aux_cameras": {k: v["stats"] for k, v in aligned_aux.items()},
            "brush_total_images": int(rec_fused.num_reg_images()),
            "atlas_total_views": len(atlas_views),
            "brush_seed_points": int(pts_added),
            "accumulated_drive_length_m": round(accum_len_m, 1),
        },
        "path_samples": path_samples,
        "frames": chase_frames,
    }
    (fused_dir / "ground_and_chase.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    (fused_dir / "atlas_views.json").write_text(json.dumps(atlas_views, indent=2), encoding="utf-8")
    print("[v3-02] ALL 4 CAMERAS FUSED!\n" + json.dumps(out_meta["alignment"], indent=2), flush=True)


if __name__ == "__main__":
    main()
