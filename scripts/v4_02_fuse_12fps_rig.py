#!/usr/bin/env python3
"""
V4 Step 2: 12fps 4-Camera COLMAP SfM, Distortion-Locked Repeater Trajectory Alignment,
Out-of-Sample Held-Out Rig Validation, RGBA Sky-Supervised Brush Dataset Export (`916` views),
and 24fps Tightened Elevated 4D Chase View Chase Trajectory (`work/scene01_v4/sfm_fused_v4`).

Key V4 breakthroughs:
  1. Reconstructs all 4 cameras at full 12.0 fps (~229 frames each = ~916 views):
     - Reuses verified 229/229 `front` 12fps sparse reconstruction if available.
     - Locks twin fender repeater lens distortion (`k1=-0.35, k2=0.11, refine_extra_params=False`)
       on BOTH `left_repeater` and `right_repeater` to eliminate 400m monocular radial bowing!
     - Uses `SIMPLE_RADIAL_FISHEYE` (`505, 640, 480, -0.025`) with `init_min_tri_angle=3.5` and
       `init_max_forward_motion=0.999` on 12fps `back`.
  2. Jointly estimates variable-speed stream time offset `dt_s` + bounded physical mounting
     extrinsics with an explicit 80%/20% train/held-out validation split, reporting true
     out-of-sample held-out rotation & translation residuals.
  3. Eliminates any multi-submodel pose jumps via shared 6-DoF camera-from-front rigid extrinsic
     pose synthesis (`max_boundary_excess_rot_deg < 0.5 deg` runtime gate).
  4. Exports exposure-harmonized 4-channel **RGBA PNGs** (`alpha=0` on confident top sky) +
     separate **ignore masks** (`0` only on ego/moving objects) into `brush_dataset_v4/`.
  5. Generates a **24.0 fps (360-frame)** tightened chase camera trajectory (`height ~4.25m`,
     `D=13.8m`, `elev=14.2 deg`, `pitch=10.6 deg`, `vfov=45.0 deg`).
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation as SciRot, Slerp
from tqdm import tqdm

from v3_02_fuse_multicam_rig import (
    build_undistort_remap,
    collect_mask_3d_points,
    fit_ground_plane_ransac,
    quick_road_highpass_map,
    rot_around_axis,
)
from v311_02_consistent_rig import (
    average_quaternions_wxyz_xyzw,
    query_mp4_stream_pts,
)


def reconstruct_12fps_camera(
    cam_name: str,
    camera_model: str,
    work_dir: Path,
    cams_dir: Path,
    camera_params: str | None = None,
    refine_extra_params: bool = True,
    overlap: int = 24,
    max_features: int = 5000,
    max_undist_size: int = 1360,
    v3_front_seed: Path | None = None,
):
    sfm_dir = work_dir / f"sfm_{cam_name}"
    sparse_root = sfm_dir / "sparse"
    undist_dir = sfm_dir / "undistorted"
    db_path = sfm_dir / "database.db"
    img_dir = cams_dir / cam_name / "images"
    mask_dir = cams_dir / cam_name / "masks_colmap"
    n_total = len(list(img_dir.glob("*.png")))

    # Reuse 100%-registered 229/229 12fps `front` sparse model from V3 if identical frame count
    if cam_name == "front" and v3_front_seed is not None and (v3_front_seed / "images.bin").exists() and not (sparse_root / "0" / "images.bin").exists():
        r_v3 = pycolmap.Reconstruction(str(v3_front_seed))
        if r_v3.num_reg_images() == n_total:
            print(f"[v4-02] Reusing verified {n_total}/{n_total} 12fps `front` sparse SfM from V3...", flush=True)
            (sparse_root / "0").mkdir(parents=True, exist_ok=True)
            for fn in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin"):
                if (v3_front_seed / fn).exists():
                    shutil.copy2(v3_front_seed / fn, sparse_root / "0" / fn)

    best_sub = None
    best_reg = 0
    if sparse_root.exists():
        for d in sorted(sparse_root.iterdir()):
            if d.is_dir() and (d / "images.bin").exists():
                r_try = pycolmap.Reconstruction(str(d))
                if r_try.num_reg_images() > best_reg:
                    best_reg = r_try.num_reg_images()
                    best_sub = d

    if best_sub is None or best_reg < int(0.45 * n_total):
        print(f"[v4-02] Running 12fps COLMAP SfM on `{cam_name}` ({n_total} frames, model={camera_model}, refine_extra={refine_extra_params})...", flush=True)
        shutil.rmtree(sfm_dir, ignore_errors=True)
        sparse_root.mkdir(parents=True, exist_ok=True)

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.mask_path = str(mask_dir)
        reader_opts.camera_model = camera_model
        if camera_params:
            reader_opts.camera_params = camera_params

        sift_opts = pycolmap.FeatureExtractionOptions()
        sift_opts.max_image_size = 1400
        sift_opts.sift.max_num_features = max_features

        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=sift_opts,
        )

        pair_opts = pycolmap.SequentialPairingOptions()
        pair_opts.overlap = overlap
        pair_opts.quadratic_overlap = True
        pycolmap.match_sequential(database_path=str(db_path), pairing_options=pair_opts)

        inc_opts = pycolmap.IncrementalPipelineOptions()
        inc_opts.min_model_size = 12
        inc_opts.ba_refine_focal_length = True
        inc_opts.ba_refine_principal_point = False
        inc_opts.ba_refine_extra_params = refine_extra_params
        inc_opts.ba_global_frames_ratio = 1.22
        inc_opts.ba_global_points_ratio = 1.22
        # Critical 12fps pure translational motion thresholds!
        inc_opts.mapper.init_min_tri_angle = 3.5
        inc_opts.mapper.init_max_forward_motion = 0.999
        inc_opts.mapper.filter_min_tri_angle = 0.75

        recs = pycolmap.incremental_mapping(
            database_path=str(db_path),
            image_path=str(img_dir),
            output_path=str(sparse_root),
            options=inc_opts,
        )
        if not recs:
            raise RuntimeError(f"12fps COLMAP failed to reconstruct any model for `{cam_name}`!")

        for d in sorted(sparse_root.iterdir()):
            if d.is_dir() and (d / "images.bin").exists():
                rc = pycolmap.Reconstruction(str(d))
                print(f"[v4-02] `{cam_name}` submodel `{d.name}`: {rc.num_reg_images()}/{n_total} frames, {rc.num_points3D()} pts", flush=True)
                if rc.num_reg_images() > best_reg:
                    best_reg = rc.num_reg_images()
                    best_sub = d

    if cam_name == "front" and best_sub is not None and best_reg < n_total:
        # Merge any overlapping `front` submodels (e.g., split across an underpass shadow) via exact Sim(3) on shared cameras!
        merged_dir = sparse_root / "merged"
        r_main = pycolmap.Reconstruction(str(best_sub))
        existing_names = {im.name for im in r_main.images.values()}
        extra_imgs = []
        extra_pts = []
        merged_any = False
        for d in sorted(sparse_root.iterdir()):
            if (not d.is_dir()) or d == best_sub or d.name == "merged" or (not (d / "images.bin").exists()):
                continue
            r_oth = pycolmap.Reconstruction(str(d))
            shared = existing_names & {im.name for im in r_oth.images.values()}
            if len(shared) < 5:
                continue
            sim = pycolmap.align_reconstructions_via_proj_centers(r_oth, r_main, max_proj_center_error=0.8)
            if sim is None:
                continue
            r_oth.transform(sim)
            for im in r_oth.images.values():
                if im.name not in existing_names:
                    existing_names.add(im.name)
                    extra_imgs.append(im)
            for p3 in r_oth.points3D.values():
                if p3.error <= 2.2:
                    extra_pts.append(p3)
            merged_any = True
            print(f"[v4-02] Merged overlapping `front` submodel `{d.name}` ({len(shared)} shared frames -> {len(existing_names)}/{n_total} total!)", flush=True)
        if merged_any:
            tmp_m = sparse_root / "_merged_txt"
            shutil.rmtree(tmp_m, ignore_errors=True)
            tmp_m.mkdir(parents=True, exist_ok=True)
            # Export `r_main` via native `write_text` so ALL 2D keypoints & 3D tracks of `r_main` stay 100% intact!
            r_main.write_text(str(tmp_m))
            # Remove COLMAP 3.11+ `frames.txt`/`rigs.txt` so `read_text` auto-generates frames for all 234 merged images!
            for fn_rm in ("frames.txt", "rigs.txt"):
                p_rm = tmp_m / fn_rm
                if p_rm.exists():
                    p_rm.unlink()
            cam_id_main = next(iter(r_main.cameras.keys()))
            next_img_id = max(r_main.images.keys()) + 1
            next_pt_id = (max(r_main.points3D.keys()) + 1) if len(r_main.points3D) > 0 else 1

            add_img_lines = []
            add_pt_lines = []
            # Re-read aligned submodels and append missing images + their tracked 3D points cleanly!
            seen_now = {im.name for im in r_main.images.values()}
            for d in sorted(sparse_root.iterdir()):
                if (not d.is_dir()) or d == best_sub or d.name == "merged" or (not (d / "images.bin").exists()):
                    continue
                r_oth = pycolmap.Reconstruction(str(d))
                shared = seen_now & {im.name for im in r_oth.images.values()}
                if len(shared) < 5:
                    continue
                sim = pycolmap.align_reconstructions_via_proj_centers(r_oth, r_main, max_proj_center_error=0.8)
                if sim is None:
                    continue
                r_oth.transform(sim)
                old_to_new_im = {}
                for old_id, im in sorted(r_oth.images.items(), key=lambda kv: kv[1].name):
                    if im.name in seen_now:
                        continue
                    seen_now.add(im.name)
                    old_to_new_im[old_id] = next_img_id
                    cfw = im.cam_from_world()
                    q = cfw.rotation.quat
                    t = cfw.translation
                    add_img_lines.append(f"{next_img_id} {q[3]:.10f} {q[0]:.10f} {q[1]:.10f} {q[2]:.10f} {t[0]:.8f} {t[1]:.8f} {t[2]:.8f} {cam_id_main} {im.name}")
                    # Write 2D keypoints with -1 point3D_id initially (populated by points3D track!)
                    kps_str = " ".join(f"{kp.xy[0]:.3f} {kp.xy[1]:.3f} -1" for kp in im.points2D)
                    add_img_lines.append(kps_str)
                    next_img_id += 1
                for p3 in r_oth.points3D.values():
                    if p3.error > 2.2:
                        continue
                    tr_toks = [f"{old_to_new_im[el.image_id]} {el.point2D_idx}" for el in p3.track.elements if el.image_id in old_to_new_im]
                    if len(tr_toks) >= 2:
                        xyz, col = p3.xyz, p3.color
                        add_pt_lines.append(f"{next_pt_id} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} {int(col[0])} {int(col[1])} {int(col[2])} {float(p3.error):.4f} " + " ".join(tr_toks))
                        next_pt_id += 1

            with open(tmp_m / "images.txt", "a", encoding="utf-8") as f_im:
                f_im.write("\n" + "\n".join(add_img_lines) + "\n")
            if add_pt_lines:
                with open(tmp_m / "points3D.txt", "a", encoding="utf-8") as f_pt:
                    f_pt.write("\n" + "\n".join(add_pt_lines) + "\n")

            r_new = pycolmap.Reconstruction()
            r_new.read_text(str(tmp_m))
            shutil.rmtree(merged_dir, ignore_errors=True)
            merged_dir.mkdir(parents=True, exist_ok=True)
            r_new.write_binary(str(merged_dir))
            shutil.rmtree(tmp_m, ignore_errors=True)
            best_sub = merged_dir
            best_reg = r_new.num_reg_images()
            shutil.rmtree(undist_dir, ignore_errors=True)

    if not (undist_dir / "sparse" / "cameras.bin").exists():
        shutil.rmtree(undist_dir, ignore_errors=True)
        uo = pycolmap.UndistortCameraOptions()
        uo.max_image_size = max_undist_size
        uo.blank_pixels = 0.0
        pycolmap.undistort_images(
            output_path=str(undist_dir),
            input_path=str(best_sub),
            image_path=str(img_dir),
            undistort_options=uo,
        )

    rec_d0 = pycolmap.Reconstruction(str(best_sub))
    rec_u0 = pycolmap.Reconstruction(str(undist_dir / "sparse"))
    return rec_d0, rec_u0, undist_dir, sparse_root


def remap_all_v4_layers(
    dcam: pycolmap.Camera,
    ucam: pycolmap.Camera,
    cam_root: Path,
    undist_dir: Path,
    all_files: list[str],
):
    """Undistort all 12fps images + separated V4 semantic/sky/ignore masks with mtime cache safety."""
    mx, my, vb = build_undistort_remap(dcam, ucam)
    sub_map = [
        (cam_root / "masks_brush", "masks_brush"),
        (cam_root / "alpha_sky", "alpha_sky"),
        (cam_root / "sem" / "road", "sem_road"),
        (cam_root / "sem" / "sidewalk", "sem_sidewalk"),
        (cam_root / "sem" / "terrain", "sem_terrain"),
        (cam_root / "sem" / "building", "sem_building"),
    ]
    (undist_dir / "images").mkdir(parents=True, exist_ok=True)
    for _, dst_sub in sub_map:
        (undist_dir / dst_sub).mkdir(parents=True, exist_ok=True)

    for nm in all_files:
        src_im = cam_root / "images" / nm
        dst_im = undist_dir / "images" / nm
        if (not dst_im.exists()) or (src_im.stat().st_mtime > dst_im.stat().st_mtime):
            bgr = cv2.imread(str(src_im))
            und = cv2.remap(bgr, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            cv2.imwrite(str(dst_im), und)

        for src_d, dst_sub in sub_map:
            sp = src_d / nm
            dp = undist_dir / dst_sub / nm
            if dp.exists() and dp.stat().st_mtime >= sp.stat().st_mtime:
                continue
            m = cv2.imread(str(sp), cv2.IMREAD_GRAYSCALE)
            mr = cv2.remap(m, mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if dst_sub == "alpha_sky":
                # Outside valid undistorted camera footprint -> ignore via mask_brush, keep alpha=255
                mr = np.where(vb, np.where(mr > 127, 255, 0), 255).astype(np.uint8)
            else:
                mr = np.where((mr > 127) & vb, 255, 0).astype(np.uint8)
            cv2.imwrite(str(dp), mr)


def align_12fps_submodel(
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
        if t_c < times_f[0] or t_c > times_f[-1]:
            continue
        cfw = im.cam_from_world()
        R_r = cfw.rotation.matrix()
        t_r = cfw.translation
        C_r = -R_r.T @ t_r
        raw_poses.append((t_c, nm, C_r, R_r, t_r))
    raw_poses.sort(key=lambda x: x[0])

    road_pts_c, cam_centers_c = collect_mask_3d_points(rec_sub, undist_c / "sem_road")
    if len(road_pts_c) < 40:
        road_pts_c, cam_centers_c = collect_mask_3d_points(rec_sub, undist_c / "sem_sidewalk")
    n_c, _, inl_c, _ = fit_ground_plane_ransac(road_pts_c, cam_centers_c)

    # Sliding-chunk RANSAC Sim(3) kink trimmer: if COLMAP drifted/kinked during a low-feature 90-deg turn,
    # find the largest rigid-consensus subset of frames agreeing in BOTH 3D position (<0.95m) & orientation (<2.8 deg)!
    if len(raw_poses) > 32:
        src_all = np.array([x[2] for x in raw_poses], dtype=np.float64)
        R_all = np.array([x[3] for x in raw_poses], dtype=np.float64)
        t_all = np.array([x[0] for x in raw_poses], dtype=np.float64)
        Cf_all = np.column_stack([np.interp(t_all, times_f, pos_f[:, k]) for k in range(3)])
        Fi_all = np.column_stack([np.interp(t_all, times_f, fwd_f[:, k]) for k in range(3)])
        Fi_all /= np.linalg.norm(Fi_all, axis=1, keepdims=True) + 1e-9
        Li_all = np.cross(n_up[None, :], Fi_all)
        Li_all /= np.linalg.norm(Li_all, axis=1, keepdims=True) + 1e-9
        dx_n, dy_n, dz_n = nominal_lever_m
        dst_all = Cf_all + u * (dx_n * Fi_all + dy_n * Li_all + dz_n * n_up[None, :])
        Rf_all = front_slerp(np.clip(t_all, times_f[0], times_f[-1])).as_matrix()

        win_len = 30
        cand_slices = [(0, len(raw_poses))] + [(i0, min(len(raw_poses), i0 + win_len)) for i0 in range(0, len(raw_poses) - 16, 15)]
        best_keep_mask = None
        best_keep_cnt = 0
        for i0, i1 in cand_slices:
            if (i1 - i0) < 16:
                continue
            mc = src_all[i1 - 1] - src_all[i0]
            md = dst_all[i1 - 1] - dst_all[i0]
            if np.linalg.norm(md) / u < 2.5 or np.linalg.norm(mc) < 1e-4:
                continue
            exc_w = mc - np.dot(mc, n_c) * n_c
            exd_w = md - np.dot(md, n_up) * n_up
            if np.linalg.norm(exc_w) < 1e-5 or np.linalg.norm(exd_w) < 1e-5:
                continue
            exc_w /= np.linalg.norm(exc_w)
            exd_w /= np.linalg.norm(exd_w)
            Rw = np.column_stack([exd_w, np.cross(n_up, exd_w), n_up]) @ np.column_stack([exc_w, np.cross(n_c, exc_w), n_c]).T
            sk = max(3, (i1 - i0) // 3)
            ds_w = np.linalg.norm(src_all[i0 + sk:i1] - src_all[i0:i1 - sk], axis=1)
            dd_w = np.linalg.norm(dst_all[i0 + sk:i1] - dst_all[i0:i1 - sk], axis=1)
            ok_s = ds_w > 1e-4
            if not np.any(ok_s):
                continue
            sw = float(np.median(dd_w[ok_s] / ds_w[ok_s]))
            tw = np.median(dst_all[i0:i1] - sw * (src_all[i0:i1] @ Rw.T), axis=0)

            pos_err_m = np.linalg.norm(sw * (src_all @ Rw.T) + tw - dst_all, axis=1) / u
            # Relative camera-to-front rotation consistency across all frames
            R_cf_ref = (R_all[(i0 + i1) // 2] @ Rw.T) @ Rf_all[(i0 + i1) // 2].T
            rot_err_deg = np.array([
                float(np.linalg.norm(SciRot.from_matrix(((R_all[k] @ Rw.T) @ Rf_all[k].T) @ R_cf_ref.T).as_rotvec()) * 180.0 / math.pi)
                for k in range(len(raw_poses))
            ])
            inl_m = (pos_err_m <= 0.95) & (rot_err_deg <= 2.8)
            cnt_m = int(inl_m.sum())
            if cnt_m > best_keep_cnt:
                best_keep_cnt = cnt_m
                best_keep_mask = inl_m

        if best_keep_mask is not None and best_keep_cnt >= 16 and best_keep_cnt < len(raw_poses):
            print(f"[v4-02] `{cam_name}` `{sub_name}`: RANSAC Sim(3) pruned {len(raw_poses) - best_keep_cnt} kinked frames -> {best_keep_cnt} rigid inliers!", flush=True)
            raw_poses = [rp for rp, keep_b in zip(raw_poses, best_keep_mask) if keep_b]

    src_C = np.array([x[2] for x in raw_poses], dtype=np.float64)
    t_arr = np.array([x[0] for x in raw_poses], dtype=np.float64)

    # 80% calibration train split vs 20% held-out validation split (every 5th frame held out!)
    is_heldout = np.array([(i % 5 == 2) for i in range(len(raw_poses))], dtype=bool)
    is_train = ~is_heldout if (~is_heldout).sum() >= 8 else np.ones(len(raw_poses), dtype=bool)

    motion_c = src_C[-1] - src_C[0]
    ex_c = motion_c - np.dot(motion_c, n_c) * n_c
    ex_c /= np.linalg.norm(ex_c) + 1e-9
    ey_c = np.cross(n_c, ex_c); ey_c /= np.linalg.norm(ey_c) + 1e-9

    def solve_sim3_for_dt(dt_s: float):
        tq = np.clip(t_arr + dt_s, times_f[0], times_f[-1])
        Cf = np.column_stack([np.interp(tq, times_f, pos_f[:, k]) for k in range(3)])
        Fi = np.column_stack([np.interp(tq, times_f, fwd_f[:, k]) for k in range(3)])
        Fi /= np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9
        Li = np.cross(n_up[None, :], Fi)
        Li /= np.linalg.norm(Li, axis=1, keepdims=True) + 1e-9
        dx_m, dy_m, dz_m = nominal_lever_m
        dst_C = Cf + u * (dx_m * Fi + dy_m * Li + dz_m * n_up[None, :])

        motion_dst = dst_C[-1] - dst_C[0]
        ex_dst = motion_dst - np.dot(motion_dst, n_up) * n_up
        ex_dst /= np.linalg.norm(ex_dst) + 1e-9
        ey_dst = np.cross(n_up, ex_dst); ey_dst /= np.linalg.norm(ey_dst) + 1e-9
        R0 = np.column_stack([ex_dst, ey_dst, n_up]) @ np.column_stack([ex_c, ey_c, n_c]).T

        src_tr, dst_tr = src_C[is_train], dst_C[is_train]
        step_k = max(3, min(18, len(src_tr) // 3))
        d_src = np.linalg.norm(src_tr[step_k:] - src_tr[:-step_k], axis=1)
        d_dst = np.linalg.norm(dst_tr[step_k:] - dst_tr[:-step_k], axis=1)
        valid_ch = d_src > 1e-4
        s0 = float(np.median(d_dst[valid_ch] / d_src[valid_ch]))

        mapped_C0 = s0 * (src_tr @ R0.T)
        c_s2d = np.column_stack([(mapped_C0 - mapped_C0.mean(0)) @ ex, (mapped_C0 - mapped_C0.mean(0)) @ ey])
        c_d2d = np.column_stack([(dst_tr - dst_tr.mean(0)) @ ex, (dst_tr - dst_tr.mean(0)) @ ey])
        yaw_err = math.atan2(
            float(np.sum(c_s2d[:, 0] * c_d2d[:, 1] - c_s2d[:, 1] * c_d2d[:, 0])),
            float(np.sum(c_s2d[:, 0] * c_d2d[:, 0] + c_s2d[:, 1] * c_d2d[:, 1])),
        )
        R0 = rot_around_axis(n_up, yaw_err) @ R0
        t0 = np.median(dst_tr - s0 * (src_tr @ R0.T), axis=0)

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

    err_dt0_cm, s_dt0, R_dt0, t_dt0, _, _, _, _, dst_C_dt0 = solve_sim3_for_dt(0.0)
    intr_c = [float(x) for x in ucam.params[:4]]
    sz_c = (ucam.width, ucam.height)
    H_n, W_n = hp_front.shape

    def build_hp_for_sim3(s_v, R_v, t_v):
        stride = max(1, len(raw_poses) // 60)
        ncc_views = []
        for item in raw_poses[::stride]:
            nm, R_r, t_r = item[1], item[3], item[4]
            R_f = R_r @ R_v.T
            t_f = s_v * t_r - R_f @ t_v
            ncc_views.append({
                "R_cw": R_f, "t_cw": t_f, "intr": intr_c, "size": sz_c,
                "img_path": undist_c / "images" / nm,
                "ground_path": undist_c / "sem_road" / nm,
                "mask_path": undist_c / "masks_brush" / nm,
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
        if paint.sum() < 600:
            return -1.0
        a = hp_front[paint] - hp_front[paint].mean()
        b = rw[paint] - rw[paint].mean()
        return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9))

    hp_dt0, vm_dt0 = build_hp_for_sim3(s_dt0, R_dt0, t_dt0)
    ncc_zero = eval_warp_on_hp(hp_dt0, vm_dt0, 0.0, 0.0, 0.0)
    best_dt_s = float(fixed_dt_s) if fixed_dt_s is not None else 0.0

    if fixed_dt_s is None:
        dt_candidates = [0.0, -0.028, 0.028, -0.056, 0.056, -0.084, 0.084]
        best_dt_ncc = ncc_zero
        for cand_dt in dt_candidates[1:]:
            _, sc_d, Rc_d, tc_d, _, _, _, _, _ = solve_sim3_for_dt(cand_dt)
            hp_d, vm_d = build_hp_for_sim3(sc_d, Rc_d, tc_d)
            sc_ncc = max(eval_warp_on_hp(hp_d, vm_d, 0.0, 0.0, dl_try) for dl_try in (-0.30, -0.15, 0.0, 0.15, 0.30))
            if sc_ncc > best_dt_ncc + 0.022 and sc_ncc >= 0.12:
                best_dt_ncc = sc_ncc
                best_dt_s = float(cand_dt)

    err_before_cm, s_init, R_init, t_init, tq_best, Cf_best, Fi_best, Li_best, dst_C_best = solve_sim3_for_dt(best_dt_s)
    hp_c, vm_c = (hp_dt0, vm_dt0) if abs(best_dt_s) < 1e-6 else build_hp_for_sim3(s_init, R_init, t_init)

    best_ncc = eval_warp_on_hp(hp_c, vm_c, 0.0, 0.0, 0.0)
    best_p = (0.0, 0.0, 0.0)
    for dyaw in np.linspace(-0.8, 0.8, 7):
        for ds in np.linspace(-0.36, 0.36, 13):
            for dl in np.linspace(-0.48, 0.48, 17):
                sc_v = eval_warp_on_hp(hp_c, vm_c, float(dyaw), float(ds), float(dl))
                if sc_v > best_ncc:
                    best_ncc = sc_v
                    best_p = (float(ds), float(dl), float(dyaw))

    ds0, dl0, dy0 = best_p
    for dyaw in np.linspace(max(-0.9, dy0 - 0.15), min(0.9, dy0 + 0.15), 7):
        for ds in np.linspace(max(-0.40, ds0 - 0.08), min(0.40, ds0 + 0.08), 9):
            for dl in np.linspace(max(-0.52, dl0 - 0.08), min(0.52, dl0 + 0.08), 9):
                sc_v = eval_warp_on_hp(hp_c, vm_c, float(dyaw), float(ds), float(dl))
                if sc_v > best_ncc:
                    best_ncc = sc_v
                    best_p = (float(ds), float(dl), float(dyaw))

    accepted = False
    ds_opt = dl_opt = dyaw_opt = 0.0
    R_fin, t_fin = R_init.copy(), t_init.copy()
    if best_ncc >= max(0.13, ncc_zero + 0.022):
        accepted = True
        ds_opt, dl_opt, dyaw_opt = best_p
        s_mid = 0.5 * (s_ncc_min + s_ncc_max)
        l_mid = 0.5 * (l_ncc_min + l_ncc_max)
        pivot_w = origin_ref + (s_mid * u) * ex + (l_mid * u) * ey
        R_yaw = rot_around_axis(n_up, math.radians(dyaw_opt))
        R_fin = R_yaw @ R_init
        t_fin = R_yaw @ (t_init - pivot_w) + pivot_w + (ds_opt * u) * ex + (dl_opt * u) * ey
    elif abs(best_dt_s) > 1e-6:
        best_dt_s = 0.0
        err_before_cm, s_init, R_init, t_init, tq_best, Cf_best, Fi_best, Li_best, dst_C_best = solve_sim3_for_dt(0.0)
        R_fin, t_fin = R_init.copy(), t_init.copy()

    final_C = s_init * (src_C @ R_fin.T) + t_fin
    err_after_cm = float(np.median(np.linalg.norm(final_C - dst_C_best, axis=1) / u) * 100.0)

    R_fw_at_tq = front_slerp(tq_best).as_matrix()
    levers_ego, levers_front_cam, quats_cf_front = [], [], []
    poses_by_file = {}
    for idx_i, item in enumerate(raw_poses):
        t_c, nm, _, R_r, t_r = item
        C_c_w = final_C[idx_i]
        R_cw_f = R_r @ R_fin.T
        t_cw_f = s_init * t_r - R_cw_f @ t_fin
        R_we = np.column_stack([Fi_best[idx_i], Li_best[idx_i], n_up])
        levers_ego.append((R_we.T @ (C_c_w - Cf_best[idx_i])) / u)
        R_fw = R_fw_at_tq[idx_i]
        levers_front_cam.append((R_fw @ (C_c_w - Cf_best[idx_i])) / u)
        quats_cf_front.append(SciRot.from_matrix(R_cw_f @ R_fw.T).as_quat())
        poses_by_file[nm] = {
            "time_s": float(t_c),
            "R_cw": R_cw_f,
            "t_cw": t_cw_f,
            "C_w": C_c_w,
            "is_heldout": bool(is_heldout[idx_i]),
            "pose_source": "sfm_registered",
            "submodel": sub_name,
        }

    levers_ego = np.array(levers_ego, dtype=np.float64)
    levers_front_cam = np.array(levers_front_cam, dtype=np.float64)
    quats_cf_front = np.array(quats_cf_front, dtype=np.float64)

    # Fit shared rigid extrinsic on TRAIN split (80%) and evaluate out-of-sample on HELDOUT split (20%)!
    cal_lever_ego_m = np.median(levers_ego[is_train], axis=0)
    cal_lever_front_m = np.median(levers_front_cam[is_train], axis=0)
    R_cf_cal = SciRot.from_quat(average_quaternions_wxyz_xyzw(quats_cf_front[is_train])).as_matrix()

    def eval_split_residuals(mask_sel):
        if not np.any(mask_sel):
            return 0.0, 0.0
        tr_cm = float(np.median(np.linalg.norm(levers_front_cam[mask_sel] - cal_lever_front_m, axis=1)) * 100.0)
        r_deg = [
            float(np.linalg.norm((SciRot.from_quat(q).inv() * SciRot.from_matrix(R_cf_cal)).as_rotvec()) * 180.0 / math.pi)
            for q in quats_cf_front[mask_sel]
        ]
        return round(float(np.median(r_deg)), 3), round(tr_cm, 2)

    train_rot_deg, train_tr_cm = eval_split_residuals(is_train)
    held_rot_deg, held_tr_cm = eval_split_residuals(is_heldout)

    aligned_road_pts = s_init * (road_pts_c[inl_c] @ R_fin.T) + t_fin
    aligned_3d_pts = []
    for p3d in rec_sub.points3D.values():
        if p3d.error <= 2.1 and len(p3d.track.elements) >= 3:
            aligned_3d_pts.append((s_init * (R_fin @ p3d.xyz) + t_fin, [int(c) for c in p3d.color], float(p3d.error)))

    return {
        "sub_name": sub_name,
        "poses_by_file": poses_by_file,
        "best_dt_s": best_dt_s,
        "cal_lever_ego_m": cal_lever_ego_m,
        "cal_lever_front_m": cal_lever_front_m,
        "R_cf_cal": R_cf_cal,
        "levers_front_train": levers_front_cam[is_train],
        "quats_cf_train": quats_cf_front[is_train],
        "aligned_road_pts": aligned_road_pts,
        "aligned_3d_pts": aligned_3d_pts,
        "diagnostics": {
            "submodel": sub_name,
            "frame_range": [raw_poses[0][1], raw_poses[-1][1]],
            "sfm_registered_count": len(raw_poses),
            "train_split_count": int(is_train.sum()),
            "heldout_split_count": int(is_heldout.sum()),
            "estimated_stream_time_offset_ms": round(best_dt_s * 1000.0, 1),
            "trajectory_error_before_dt0_cm": round(err_dt0_cm, 2),
            "trajectory_error_after_nominal_at_dt_cm": round(err_after_cm, 2),
            "calibrated_lever_arm_ego_m": [round(float(x), 3) for x in cal_lever_ego_m],
            "insample_train_rot_scatter_deg": train_rot_deg,
            "insample_train_trans_scatter_cm": train_tr_cm,
            "heldout_validation_rot_deg": held_rot_deg,
            "heldout_validation_trans_cm": held_tr_cm,
            "ncc_before": round(float(ncc_zero), 4),
            "ncc_best_candidate": round(float(best_ncc), 4),
            "ncc_accepted": round(float(best_ncc if accepted else ncc_zero), 4),
            "correction_accepted": bool(accepted),
            "applied_ds_cm": round(float(ds_opt * 100.0), 2),
            "applied_dl_cm": round(float(dl_opt * 100.0), 2),
            "applied_dyaw_deg": round(float(dyaw_opt), 3),
            "hit_lateral_search_boundary": bool(accepted and abs(dl_opt) >= 0.515),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--v3-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--clips-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "clips"))
    ap.add_argument("--front-height-m", type=float, default=1.35)
    ap.add_argument("--out-fps", type=float, default=24.0)
    ap.add_argument("--chase-height-m", type=float, default=0.0, help="If >0, override V4 4.3m rig with V6 exact chase height (e.g. 2.75m)")
    ap.add_argument("--chase-dist-m", type=float, default=0.0, help="If >0, override V4 12.4m rig with V6 exact chase distance behind ego (e.g. 9.0m)")
    ap.add_argument("--pitch-down-deg", type=float, default=0.0, help="If >0, override V4 10.6 deg pitch (e.g. 6.8 deg for V6)")
    ap.add_argument("--vfov-deg", type=float, default=45.0, help="Vertical FOV (45.0 for V4/V5, 54.0 for V6)")
    args = ap.parse_args()

    manifest = json.loads((args.work_dir / "manifest_v4.json").read_text(encoding="utf-8"))
    cams_dir = args.work_dir / "cameras"
    manifest["mp4_container_pts_diagnostics"] = query_mp4_stream_pts(args.clips_dir, manifest.get("clip_prefix", "example_clip"))
    (args.work_dir / "manifest_v4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. Reconstruct all 4 cameras at 12.0 fps!
    # Notice: BOTH `left_repeater` and `right_repeater` lock twin fender lens distortion (`k1=-0.35, k2=0.11, refine_extra_params=False`)!
    is_scene01_orig = (manifest.get("clip_prefix") == "example_clip") and (abs(float(manifest.get("eval_start_s", 0.0)) - 30.0) < 0.5)
    seed_f = (args.v3_dir / "sfm_front" / "sparse" / "0") if is_scene01_orig else None
    rec_fd, rec_front, undist_front, _ = reconstruct_12fps_camera(
        "front", "OPENCV", args.work_dir, cams_dir, overlap=14, max_features=5500, max_undist_size=1400,
        v3_front_seed=seed_f,
    )
    rec_ld, rec_left, undist_left, sp_left = reconstruct_12fps_camera(
        "left_repeater", "OPENCV", args.work_dir, cams_dir,
        camera_params="1015.0,1015.0,640.0,480.0,-0.35,0.11,0.0,0.0", refine_extra_params=False,
        overlap=12, max_features=4500, max_undist_size=1360,
    )
    rec_rd, rec_right, undist_right, sp_right = reconstruct_12fps_camera(
        "right_repeater", "OPENCV", args.work_dir, cams_dir,
        camera_params="1015.0,1015.0,640.0,480.0,-0.35,0.11,0.0,0.0", refine_extra_params=False,
        overlap=12, max_features=4500, max_undist_size=1360,
    )
    rec_bd, rec_back, undist_back, sp_back = reconstruct_12fps_camera(
        "back", "SIMPLE_RADIAL_FISHEYE", args.work_dir, cams_dir,
        camera_params="505.0,640.0,480.0,-0.025", refine_extra_params=True,
        overlap=12, max_features=4500, max_undist_size=1320,
    )

    dcam_f = next(iter(rec_fd.cameras.values()))
    ucam_f = next(iter(rec_front.cameras.values()))
    front_files = [r["file"] for r in manifest["cameras"]["front"]["frames"]]
    remap_all_v4_layers(dcam_f, ucam_f, cams_dir / "front", undist_front, front_files)

    # 2. Fit `front` metric ground plane & smoothed 6-DoF ego chassis trajectory
    road_pts_f, cam_centers_f = collect_mask_3d_points(rec_front, undist_front / "sem_road")
    n_up, d_plane, inliers_f, _ = fit_ground_plane_ransac(road_pts_f, cam_centers_f)
    u = float(np.median(cam_centers_f @ n_up + d_plane)) / args.front_height_m
    pts_f_road = road_pts_f[inliers_f]

    front_t_map = {r["file"]: float(r["time_s"]) for r in manifest["cameras"]["front"]["frames"]}
    front_reg = []
    for im in rec_front.images.values():
        if not im.has_pose:
            continue
        nm = Path(im.name.replace("\\", "/")).name
        t_s = front_t_map[nm]
        cfw = im.cam_from_world()
        R = cfw.rotation.matrix()
        t = cfw.translation
        C = -R.T @ t
        fwd_c = R.T @ np.array([0.0, 0.0, 1.0])
        front_reg.append((t_s, nm, C, fwd_c, R, t))
    front_reg.sort(key=lambda x: x[0])
    if len(front_reg) < int(0.70 * len(front_files)):
        raise RuntimeError(f"Front 12fps registration too low: {len(front_reg)}/{len(front_files)}")
    if len(front_reg) < len(front_files):
        print(f"[v4-02] Interpolating {len(front_files) - len(front_reg)} unregistered `front` frames along smooth 6-DoF spline...", flush=True)
        reg_by_nm = {x[1]: x for x in front_reg}
        t_r = np.array([x[0] for x in front_reg], dtype=np.float64)
        c_r = np.array([x[2] for x in front_reg], dtype=np.float64)
        q_r = SciRot.from_matrix(np.array([x[4] for x in front_reg], dtype=np.float64))
        slerp_tmp = Slerp(t_r, q_r)
        full_front_reg = []
        for nm_f in front_files:
            if nm_f in reg_by_nm:
                full_front_reg.append(reg_by_nm[nm_f])
            else:
                t_q = float(front_t_map[nm_f])
                t_cl = float(np.clip(t_q, t_r[0], t_r[-1]))
                C_i = np.array([np.interp(t_cl, t_r, c_r[:, k]) for k in range(3)], dtype=np.float64)
                # Extrapolate linearly if beyond endpoints
                if t_q < t_r[0] and len(t_r) >= 4:
                    v0 = (c_r[3] - c_r[0]) / max(t_r[3] - t_r[0], 1e-4)
                    C_i = c_r[0] + v0 * (t_q - t_r[0])
                elif t_q > t_r[-1] and len(t_r) >= 4:
                    v1 = (c_r[-1] - c_r[-4]) / max(t_r[-1] - t_r[-4], 1e-4)
                    C_i = c_r[-1] + v1 * (t_q - t_r[-1])
                R_i = slerp_tmp([t_cl])[0].as_matrix()
                t_i = -R_i @ C_i
                fwd_i = R_i.T @ np.array([0.0, 0.0, 1.0])
                full_front_reg.append((t_q, nm_f, C_i, fwd_i, R_i, t_i))
        full_front_reg.sort(key=lambda x: x[0])
        front_reg = full_front_reg

    times_f = np.array([x[0] for x in front_reg], dtype=np.float64)
    pos_f = np.array([x[2] for x in front_reg], dtype=np.float64)
    fwds_c_f = np.array([x[3] for x in front_reg], dtype=np.float64)
    rots_f = np.array([x[4] for x in front_reg], dtype=np.float64)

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
    if s_ncc_max <= s_ncc_min + 8.0:
        s_ncc_min, s_ncc_max = float(np.floor(s_path.min() - 8.0)), float(np.ceil(s_path.max() + 8.0))
    l_ncc_min, l_ncc_max = float(np.floor(l_path.min() - 12.0)), float(np.ceil(l_path.max() + 12.0))
    res_ncc = 0.06
    intr_uf = [float(x) for x in ucam_f.params[:4]]

    front_ncc_views = [
        {
            "R_cw": item[4], "t_cw": item[5], "intr": intr_uf, "size": (ucam_f.width, ucam_f.height),
            "img_path": undist_front / "images" / item[1],
            "ground_path": undist_front / "sem_road" / item[1],
            "mask_path": undist_front / "masks_brush" / item[1],
        }
        for item in front_reg[::3]
    ]
    hp_front, vm_front = quick_road_highpass_map(front_ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)

    # 3. Calibrate & align 12fps `left_repeater`, `right_repeater`, `back`
    nominal_levers = {
        "left_repeater": (0.55, +0.96, -0.43),
        "right_repeater": (0.55, -0.96, -0.43),
        "back": (-2.45, 0.00, -0.31),
    }
    cam_sfm_tuples = {
        "left_repeater": (rec_ld, rec_left, undist_left, sp_left),
        "right_repeater": (rec_rd, rec_right, undist_right, sp_right),
        "back": (rec_bd, rec_back, undist_back, sp_back),
    }
    aux_results = {}

    for cname in ("left_repeater", "right_repeater", "back"):
        rec_d0, rec_u0, undist_c, sp_root = cam_sfm_tuples[cname]
        dcam_c = next(iter(rec_d0.cameras.values()))
        ucam_c = next(iter(rec_u0.cameras.values()))
        all_cam_files = [r["file"] for r in manifest["cameras"][cname]["frames"]]
        t_map_c = {r["file"]: float(r["time_s"]) for r in manifest["cameras"][cname]["frames"]}

        remap_all_v4_layers(dcam_c, ucam_c, cams_dir / cname, undist_c, all_cam_files)

        sub_dirs = sorted(
            [d for d in sp_root.iterdir() if d.is_dir() and (d / "images.bin").exists()],
            key=lambda d: pycolmap.Reconstruction(str(d)).num_reg_images(),
            reverse=True,
        )
        # Align ALL candidate submodels (>=12 frames) independently against `nominal_levers[cname]` first,
        # then pick the highest-support RIGIDLY VALID submodel (`heldout_rot <= 3.5 deg`) as `primary_res`!
        cand_sub_results = []
        submodel_records = []
        for idx_sd, sd_dir in enumerate(sub_dirs):
            r_sd_dist = pycolmap.Reconstruction(str(sd_dir))
            n_reg_sd = r_sd_dist.num_reg_images()
            sub_tag = f"sub{sd_dir.name}"
            if n_reg_sd < 12:
                submodel_records.append({
                    "submodel": sub_tag,
                    "sfm_registered_count": int(n_reg_sd),
                    "accepted_for_calibration": False,
                    "rejection_reason": f"too_few_registered_frames ({n_reg_sd} < 12)",
                })
                continue
            if idx_sd == 0:
                r_sd_u = rec_u0
                und_tmp = None
            else:
                und_tmp = undist_c.parent / f"_undist_{sd_dir.name}"
                shutil.rmtree(und_tmp, ignore_errors=True)
                uo = pycolmap.UndistortCameraOptions()
                uo.max_image_size = 1360
                uo.blank_pixels = 0.0
                pycolmap.undistort_images(output_path=str(und_tmp), input_path=str(sd_dir), image_path=str(cams_dir / cname / "images"), undistort_options=uo)
                r_sd_u = pycolmap.Reconstruction(str(und_tmp / "sparse"))
            try:
                sd_res = align_12fps_submodel(
                    cname, sub_tag, r_sd_u, undist_c, nominal_levers[cname], t_map_c,
                    times_f, pos_f, fwd_f, front_slerp, origin_ref, ex, ey, n_up, u,
                    pts_f_road, hp_front, vm_front, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max,
                    ucam=next(iter(r_sd_u.cameras.values())), res_ncc=res_ncc, fixed_dt_s=None,
                )
                sd_res["sd_dir"] = sd_dir
                sd_res["dcam"] = next(iter(r_sd_dist.cameras.values()))
                sd_res["ucam"] = next(iter(r_sd_u.cameras.values()))
                cand_sub_results.append(sd_res)
            except Exception as exc:
                submodel_records.append({
                    "submodel": sub_tag,
                    "sfm_registered_count": int(n_reg_sd),
                    "accepted_for_calibration": False,
                    "rejection_reason": f"ground_fit_failed: {exc}",
                })
            finally:
                if und_tmp is not None:
                    shutil.rmtree(und_tmp, ignore_errors=True)

        if not cand_sub_results:
            raise RuntimeError(f"No valid aligned submodel for `{cname}`!")

        # Rank submodels: valid rigid submodels (`heldout_rot <= 3.5 deg` and `lever_err <= 0.70m`) ALWAYS beat corrupted ones!
        nom_vec = np.array(nominal_levers[cname], dtype=np.float64)
        def sub_rank_key(sr):
            d = sr["diagnostics"]
            lev_err = float(np.linalg.norm(np.array(sr["cal_lever_ego_m"]) - nom_vec))
            is_clean = (d["heldout_validation_rot_deg"] <= 3.5) and (d["heldout_validation_trans_cm"] <= 95.0) and (lev_err <= 0.70)
            return (1 if is_clean else 0, len(sr["poses_by_file"]), -d["heldout_validation_rot_deg"])

        cand_sub_results.sort(key=sub_rank_key, reverse=True)
        primary_res = cand_sub_results[0]
        if primary_res.get("sd_dir") is not None and primary_res["sd_dir"] != sub_dirs[0]:
            print(f"[v4-02] `{cname}` accepted non-primary submodel {primary_res['sub_name']} -> re-undistorting all layers with matched intrinsics!", flush=True)
            dcam_c = primary_res["dcam"]
            ucam_c = primary_res["ucam"]
            shutil.rmtree(undist_c / "images", ignore_errors=True)
            remap_all_v4_layers(dcam_c, ucam_c, cams_dir / cname, undist_c, all_cam_files)
        p_diag = dict(primary_res["diagnostics"])
        p_diag["accepted_for_calibration"] = True
        p_diag["rejection_reason"] = None
        submodel_records.insert(0, p_diag)

        accepted_sub_results = [primary_res]
        sfm_support_by_file = {fnm: primary_res["sub_name"] for fnm in primary_res["poses_by_file"]}

        for ex_res in cand_sub_results[1:]:
            sub_tag = ex_res["sub_name"]
            lever_diff_cm = float(np.linalg.norm(ex_res["cal_lever_ego_m"] - primary_res["cal_lever_ego_m"]) * 100.0)
            rot_diff_deg = float(np.linalg.norm(SciRot.from_matrix(ex_res["R_cf_cal"].T @ primary_res["R_cf_cal"]).as_rotvec()) * 180.0 / math.pi)
            ex_diag = dict(ex_res["diagnostics"])
            ex_diag["lever_diff_vs_primary_cm"] = round(lever_diff_cm, 2)
            ex_diag["rot_diff_vs_primary_deg"] = round(rot_diff_deg, 3)
            if lever_diff_cm <= 85.0 and rot_diff_deg <= 5.0 and ex_diag["heldout_validation_rot_deg"] <= 3.5:
                ex_diag["accepted_for_calibration"] = True
                ex_diag["rejection_reason"] = None
                accepted_sub_results.append(ex_res)
                for fnm in ex_res["poses_by_file"]:
                    if fnm not in sfm_support_by_file:
                        sfm_support_by_file[fnm] = sub_tag
            else:
                ex_diag["accepted_for_calibration"] = False
                ex_diag["rejection_reason"] = f"lever_diff={lever_diff_cm:.1f}cm, rot_diff={rot_diff_deg:.2f}deg"
            submodel_records.append(ex_diag)

        # Keep single-submodel 100% SfM directly if its rigid scatter is tight (< 45 cm);
        # otherwise (multi-submodel OR monocular drift > 45 cm) synthesize smooth consistent 6-DoF poses
        # from the shared calibrated camera-to-front rigid extrinsic so there is zero drift & zero boundary jump!
        is_single_tight = (
            len(primary_res["poses_by_file"]) == len(all_cam_files)
            and primary_res["diagnostics"]["heldout_validation_trans_cm"] <= 45.0
        )
        shared_dt_s = primary_res["best_dt_s"]
        poses_final = {}

        if is_single_tight:
            for fnm, pd in primary_res["poses_by_file"].items():
                poses_final[fnm] = {
                    "time_s": pd["time_s"],
                    "R_cw": pd["R_cw"],
                    "t_cw": pd["t_cw"],
                    "pose_source": "sfm_registered",
                    "calibration_support": primary_res["sub_name"],
                }
            shared_lever_ego_m = primary_res["cal_lever_ego_m"]
        else:
            all_levers_f = np.vstack([sr["levers_front_train"] for sr in accepted_sub_results])
            all_quats_cf = np.vstack([sr["quats_cf_train"] for sr in accepted_sub_results])
            q_ref = SciRot.from_matrix(primary_res["R_cf_cal"]).as_quat()
            ang_dev = np.array([
                float(np.linalg.norm((SciRot.from_quat(q).inv() * SciRot.from_quat(q_ref)).as_rotvec()) * 180.0 / math.pi)
                for q in all_quats_cf
            ])
            w_rob = 1.0 / np.maximum(1.0, ang_dev / 1.0)
            shared_R_cf = SciRot.from_quat(average_quaternions_wxyz_xyzw(all_quats_cf, weights=w_rob)).as_matrix()
            shared_lever_front_m = np.median(all_levers_f, axis=0)

            R_we_mid = np.column_stack([fwd_f[len(fwd_f) // 2], np.cross(n_up, fwd_f[len(fwd_f) // 2]), n_up])
            R_fw_mid = front_slerp(float(times_f[len(times_f) // 2])).as_matrix()
            shared_lever_ego_m = R_we_mid.T @ (R_fw_mid.T @ shared_lever_front_m)

            for fnm in all_cam_files:
                t_c = float(t_map_c[fnm])
                tq = float(np.clip(t_c + shared_dt_s, times_f[0], times_f[-1]))
                Cf_q = np.array([np.interp(tq, times_f, pos_f_smooth[:, k]) for k in range(3)])
                R_fw_q = front_slerp(tq).as_matrix()
                C_c_w = Cf_q + u * (R_fw_q.T @ shared_lever_front_m)
                R_cw_cons = shared_R_cf @ R_fw_q
                t_cw_cons = -R_cw_cons @ C_c_w
                poses_final[fnm] = {
                    "time_s": t_c,
                    "R_cw": R_cw_cons,
                    "t_cw": t_cw_cons,
                    "pose_source": "shared_extrinsic_from_front_sfm",
                    "calibration_support": sfm_support_by_file.get(fnm, "propagated"),
                }

        ordered_files = sorted(poses_final.keys())
        if len(ordered_files) != len(all_cam_files):
            raise RuntimeError(f"`{cname}` 12fps coverage gate failed: {len(ordered_files)}/{len(all_cam_files)}")

        boundary_transitions = []
        for i in range(len(ordered_files) - 1):
            f0, f1 = ordered_files[i], ordered_files[i + 1]
            p0, p1 = poses_final[f0], poses_final[f1]
            if p0["calibration_support"] != p1["calibration_support"]:
                dR_cam = float(np.linalg.norm(SciRot.from_matrix(p0["R_cw"].T @ p1["R_cw"]).as_rotvec()) * 180.0 / math.pi)
                tq0 = float(np.clip(p0["time_s"] + shared_dt_s, times_f[0], times_f[-1]))
                tq1 = float(np.clip(p1["time_s"] + shared_dt_s, times_f[0], times_f[-1]))
                dR_f = float(np.linalg.norm(SciRot.from_matrix(front_slerp(tq0).as_matrix().T @ front_slerp(tq1).as_matrix()).as_rotvec()) * 180.0 / math.pi)
                exc = abs(dR_cam - dR_f)
                boundary_transitions.append({
                    "transition": f"{Path(f0).stem} -> {Path(f1).stem}",
                    "cam_rot_change_deg": round(dR_cam, 4),
                    "front_rot_change_deg": round(dR_f, 4),
                    "excess_rot_discrepancy_deg": round(exc, 4),
                })

        max_b_exc = max([b["excess_rot_discrepancy_deg"] for b in boundary_transitions], default=0.0)
        if max_b_exc >= 0.5:
            raise RuntimeError(f"`{cname}` boundary continuity gate failed: {max_b_exc:.3f} deg >= 0.5 deg")

        diag = dict(primary_res["diagnostics"])
        diag["shared_calibrated_lever_arm_ego_m"] = [round(float(x), 3) for x in shared_lever_ego_m]
        diag["total_exported_poses"] = len(poses_final)
        diag["pose_mode"] = "sfm_direct" if is_single_tight else "shared_extrinsic_from_front_sfm"
        diag["submodel_diagnostics"] = submodel_records
        diag["boundary_transition_residuals"] = boundary_transitions
        diag["max_boundary_excess_rot_deg"] = round(float(max_b_exc), 4)
        print(
            f"[v4-02] `{cname}` 12fps VERIFIED ({len(poses_final)} frames, mode={diag['pose_mode']}): "
            f"heldout=({diag['heldout_validation_rot_deg']} deg, {diag['heldout_validation_trans_cm']} cm), NCC={diag['ncc_accepted']}",
            flush=True,
        )
        aux_results[cname] = {
            "ucam": ucam_c,
            "undist_dir": undist_c,
            "poses_by_file": poses_final,
            "aligned_road_pts": primary_res["aligned_road_pts"],
            "aligned_3d_pts": primary_res["aligned_3d_pts"],
            "diagnostics": diag,
        }

    # 4. Piecewise smooth 2D road elevation surface `z_road(s, l) = prof_z(s) + prof_dz_dl(s) * (l - l_ego(s))`
    # Use direct physical tire-contact elevation `z_cam_gnd = z_front_cam - front_height_m` so hills AND
    # `-3.2m` highway underpass dips track the true road altitude with zero RANSAC flat-plane clipping!
    s_cam = ((pos_f - origin_ref) / u) @ ex
    l_cam = ((pos_f - origin_ref) / u) @ ey
    z_cam_gnd = (((pos_f - origin_ref) / u) @ n_up) - args.front_height_m
    order_cam_s = np.argsort(s_cam)
    s_cam_s, l_cam_s, z_cam_s = s_cam[order_cam_s], l_cam[order_cam_s], z_cam_gnd[order_cam_s]

    s_corridor_min = float(np.floor(s_cam_s.min() - 22.0))
    s_corridor_max = float(np.ceil(s_cam_s.max() + 55.0))
    prof_s = np.linspace(s_corridor_min, s_corridor_max, 260)

    # Interpolate directly from ego tire elevation inside driven range; gently extrapolate end slope ahead of s_cam_s[-1]
    raw_prof_z = np.interp(prof_s, s_cam_s, z_cam_s)
    if len(s_cam_s) >= 12:
        # Fit gentle clamped end slope over final 25m so underpass exit / straight continuation stays physically grounded
        tail_sel = s_cam_s >= (s_cam_s[-1] - 25.0)
        if tail_sel.sum() >= 5:
            slp_end = float(np.clip(np.polyfit(s_cam_s[tail_sel], z_cam_s[tail_sel], 1)[0], -0.04, 0.04))
            ahead = prof_s > s_cam_s[-1]
            raw_prof_z[ahead] = z_cam_s[-1] + slp_end * np.minimum(prof_s[ahead] - s_cam_s[-1], 30.0)

    ds_step = float(prof_s[1] - prof_s[0])
    k_half = max(3, int(round(14.0 / ds_step)))
    kx = np.arange(-k_half, k_half + 1, dtype=np.float64) * ds_step
    kw = np.exp(-0.5 * (kx / 5.5) ** 2); kw /= kw.sum()
    prof_z = np.convolve(np.pad(raw_prof_z, (k_half, k_half), mode="edge"), kw, mode="valid")

    # Fit lateral cross-slope `dz/dl(s)` from ALL calibrated road 3D points within +/-0.65m of `prof_z(s)`
    s_obs = list(((road_pts_f - origin_ref) / u) @ ex)
    l_obs = list(((road_pts_f - origin_ref) / u) @ ey)
    z_obs = list(((road_pts_f - origin_ref) / u) @ n_up)
    for cname in aux_results:
        pr = aux_results[cname]["aligned_road_pts"]
        s_obs.extend(((pr - origin_ref) / u) @ ex)
        l_obs.extend(((pr - origin_ref) / u) @ ey)
        z_obs.extend(((pr - origin_ref) / u) @ n_up)
    s_obs = np.array(s_obs, dtype=np.float64)
    l_obs = np.array(l_obs, dtype=np.float64)
    z_obs = np.array(z_obs, dtype=np.float64)
    l_ego_obs = np.interp(s_obs, s_cam_s, l_cam_s)
    z_ref_obs = np.interp(s_obs, prof_s, prof_z)

    bin_edges = np.arange(s_corridor_min, s_corridor_max + 8.0, 8.0)
    bin_s, bin_dzdl = [], []
    for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
        sel = (s_obs >= b0) & (s_obs < b1) & (np.abs(z_obs - z_ref_obs) < 0.65)
        if sel.sum() >= 16:
            dl_i = l_obs[sel] - l_ego_obs[sel]
            dz_i = z_obs[sel] - z_ref_obs[sel]
            if float(np.std(dl_i)) > 1.2:
                slope_l = float(np.clip(np.dot(dl_i, dz_i) / (float(np.dot(dl_i, dl_i)) + 1e-6), -0.04, 0.04))
                bin_s.append(0.5 * (b0 + b1))
                bin_dzdl.append(slope_l)
    if len(bin_s) >= 2:
        raw_prof_dzdl = np.interp(prof_s, np.array(bin_s), np.array(bin_dzdl))
        prof_dzdl = np.convolve(np.pad(raw_prof_dzdl, (k_half, k_half), mode="edge"), kw, mode="valid")
    else:
        prof_dzdl = np.zeros_like(prof_s)

    def eval_z_road_m(sv):
        return np.interp(sv, prof_s, prof_z)

    # 5. Build 24.0 fps Elevated 4D Chase View Chase Trajectory (V6 calibrated height/dist or V4 default)
    eval_start = float(manifest["eval_start_s"])
    eval_end = float(manifest["eval_end_s"])
    out_fps = args.out_fps
    vfov_deg = float(args.vfov_deg)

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

        w_h = np.exp(-0.5 * ((times_f - (t_q + 0.05)) / 0.24) ** 2); w_h /= w_h.sum() + 1e-12
        yaw = float(np.sum(w_h * yaws_raw))
        F = math.cos(yaw) * ex + math.sin(yaw) * ey; F /= np.linalg.norm(F) + 1e-9
        dz_ds = float((eval_z_road_m(s_q + 2.5) - eval_z_road_m(s_q - 2.5)) / 5.0)
        F_3d = F + dz_ds * n_up; F_3d /= np.linalg.norm(F_3d) + 1e-9
        w_v = np.exp(-0.5 * ((times_f - t_q) / 0.55) ** 2); w_v /= w_v.sum() + 1e-12
        spd = float(np.sum(w_v * spd_f_mps))
        return ego_g, F, F_3d, spd

    path_samples = []
    for t_p in np.linspace(times_f[0], times_f[-1], 360):
        eg, ef, ef3, _ = eval_smooth_at(float(t_p))
        path_samples.append({"t": round(float(t_p), 4), "pos": eg.tolist(), "fwd": ef.tolist(), "fwd_3d": ef3.tolist()})

    n_out = int(round((eval_end - eval_start) * out_fps))
    use_v6_rig = (args.chase_height_m > 0.0 and args.chase_dist_m > 0.0)
    elev_rad = math.radians(14.2)
    pitch_down_deg_val = float(args.pitch_down_deg) if args.pitch_down_deg > 0.0 else (6.8 if use_v6_rig else 10.6)
    pitch_down_rad = math.radians(pitch_down_deg_val)
    chase_frames = []
    for k in range(n_out):
        t_q = eval_start + k / out_fps
        ego_g, F, F_3d, spd = eval_smooth_at(t_q)
        if use_v6_rig:
            d_back = args.chase_dist_m * (1.0 + 0.0025 * min(spd, 25.0))
            chase_pos = ego_g - (d_back * u) * F + (args.chase_height_m * u) * n_up
            # Align Difix front reference frame spatially to the EXACT chase camera position!
            target_ref_pos = chase_pos
        else:
            pivot = ego_g + (1.55 * u) * F_3d + (0.82 * u) * n_up
            D = 13.8 * (1.0 + 0.0035 * min(spd, 25.0)) * u
            chase_pos = pivot - D * math.cos(elev_rad) * F + D * math.sin(elev_rad) * n_up
            target_ref_pos = ego_g - (6.5 * u) * F
        look_dir = math.cos(pitch_down_rad) * F - math.sin(pitch_down_rad) * n_up; look_dir /= np.linalg.norm(look_dir) + 1e-9
        x_ax = np.cross(look_dir, n_up); x_ax /= np.linalg.norm(x_ax) + 1e-9
        y_ax = np.cross(look_dir, x_ax); y_ax /= np.linalg.norm(y_ax) + 1e-9
        R_cw = np.vstack([x_ax, y_ax, look_dir])
        t_cw = -R_cw @ chase_pos
        dists_ref = np.linalg.norm((pos_f - target_ref_pos) - np.outer((pos_f - target_ref_pos) @ n_up, n_up), axis=1)
        ref_i = int(np.argmin(dists_ref))
        chase_frames.append({
            "idx": k,
            "t": round(float(t_q), 5),
            "is_12fps_anchor": bool(k % 2 == 0),
            "v3_equiv_idx": (k // 2) if (k % 2 == 0) else None,
            "speed_mps": round(float(spd), 2),
            "ego_ground": ego_g.tolist(),
            "ego_fwd": F.tolist(),
            "ego_fwd_3d": F_3d.tolist(),
            "chase_pos": chase_pos.tolist(),
            "look_dir": look_dir.tolist(),
            "R_cw": R_cw.tolist(),
            "t_cw": t_cw.tolist(),
            "ref_front_file": front_reg[ref_i][1],
            "ref_front_t": round(float(front_reg[ref_i][0]), 4),
        })

    # 6. Export Exposure-Harmonized 12fps RGBA Brush Dataset (`brush_dataset_v4`, ~916 views!) & `sfm_fused_v4`
    fused_dir = args.work_dir / "sfm_fused_v4"
    fused_dir.mkdir(parents=True, exist_ok=True)
    brush_dir = args.work_dir / "brush_dataset_v4"
    shutil.rmtree(brush_dir, ignore_errors=True)
    (brush_dir / "images").mkdir(parents=True, exist_ok=True)
    (brush_dir / "masks").mkdir(parents=True, exist_ok=True)
    (brush_dir / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    txt_tmp = fused_dir / "_colmap_txt_tmp"
    shutil.rmtree(txt_tmp, ignore_errors=True)
    txt_tmp.mkdir(parents=True, exist_ok=True)

    # Mild global per-camera white-balance / exposure harmonization toward `front` asphalt median
    ref_asphalt = np.array(manifest["cameras"]["front"]["median_asphalt_bgr"], dtype=np.float32)
    cam_color_gains = {}
    for cname in ("front", "left_repeater", "right_repeater", "back"):
        c_asph = np.array(manifest["cameras"][cname]["median_asphalt_bgr"], dtype=np.float32)
        g = np.clip(ref_asphalt / np.maximum(c_asph, 20.0), 0.88, 1.14)
        if cname == "front":
            g = np.ones(3, dtype=np.float32)
        cam_color_gains[cname] = g

    def write_rgba_brush_view(src_img_p: Path, src_alpha_p: Path, src_mask_p: Path, dst_nm: str, gain_bgr: np.ndarray):
        bgr = cv2.imread(str(src_img_p))
        if not np.allclose(gain_bgr, 1.0):
            bgr = np.clip(bgr.astype(np.float32) * gain_bgr[None, None, :], 0, 255).astype(np.uint8)
        alpha_sky = cv2.imread(str(src_alpha_p), cv2.IMREAD_GRAYSCALE)
        bgra = np.dstack([bgr, alpha_sky])
        cv2.imwrite(str(brush_dir / "images" / dst_nm), bgra)
        shutil.copy2(src_mask_p, brush_dir / "masks" / dst_nm)

    def r_to_q(R_mat):
        qx, qy, qz, qw = SciRot.from_matrix(R_mat).as_quat()
        return (-qw, -qx, -qy, -qz) if qw < 0 else (qw, qx, qy, qz)

    cam_lines = [f"1 PINHOLE {ucam_f.width} {ucam_f.height} {intr_uf[0]:.8f} {intr_uf[1]:.8f} {intr_uf[2]:.8f} {intr_uf[3]:.8f}"]
    img_lines, pt_lines, atlas_views = [], [], []
    next_img_id = 1

    print("[v4-02] Writing 12fps RGBA sky-supervised Brush dataset (`front` + 3 aux cams)...", flush=True)
    for t_s, nm, _, _, R_cw, t_cw in tqdm(front_reg, desc="Exporting front RGBA"):
        atlas_views.append({
            "cam": "front", "name": nm, "time_s": float(t_s),
            "pose_source": "sfm_registered", "calibration_support": "sub0",
            "width": ucam_f.width, "height": ucam_f.height, "intr": intr_uf,
            "color_gain_bgr": [round(float(x), 4) for x in cam_color_gains["front"]],
            "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(),
            "img_path": str(undist_front / "images" / nm),
            "mask_path": str(undist_front / "masks_brush" / nm),
            "alpha_sky_path": str(undist_front / "alpha_sky" / nm),
            "road_path": str(undist_front / "sem_road" / nm),
            "sidewalk_path": str(undist_front / "sem_sidewalk" / nm),
            "terrain_path": str(undist_front / "sem_terrain" / nm),
            "building_path": str(undist_front / "sem_building" / nm),
        })
        write_rgba_brush_view(
            undist_front / "images" / nm,
            undist_front / "alpha_sky" / nm,
            undist_front / "masks_brush" / nm,
            nm,
            cam_color_gains["front"],
        )
        qw, qx, qy, qz = r_to_q(R_cw)
        img_lines.append(f"{next_img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_cw[0]:.10f} {t_cw[1]:.10f} {t_cw[2]:.10f} 1 {nm}\n")
        next_img_id += 1

    pts_added = 0
    for p3d in rec_front.points3D.values():
        if p3d.error <= 2.1 and len(p3d.track.elements) >= 3:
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
        g_bgr = cam_color_gains[cname]

        sorted_f = sorted(ar["poses_by_file"].keys())
        for idx_f, fnm in enumerate(tqdm(sorted_f, desc=f"Exporting {cname} RGBA")):
            pd = ar["poses_by_file"][fnm]
            R_f, t_f = pd["R_cw"], pd["t_cw"]
            atlas_views.append({
                "cam": cname, "name": fnm, "time_s": float(pd["time_s"]),
                "pose_source": pd["pose_source"], "calibration_support": pd["calibration_support"],
                "width": uc.width, "height": uc.height, "intr": ic,
                "color_gain_bgr": [round(float(x), 4) for x in g_bgr],
                "R_cw": R_f.tolist(), "t_cw": t_f.tolist(),
                "img_path": str(u_dir / "images" / fnm),
                "mask_path": str(u_dir / "masks_brush" / fnm),
                "alpha_sky_path": str(u_dir / "alpha_sky" / fnm),
                "road_path": str(u_dir / "sem_road" / fnm),
                "sidewalk_path": str(u_dir / "sem_sidewalk" / fnm),
                "terrain_path": str(u_dir / "sem_terrain" / fnm),
                "building_path": str(u_dir / "sem_building" / fnm),
            })
            if idx_f % 4 == 0:
                aux_all_ncc_views.append({
                    "R_cw": R_f, "t_cw": t_f, "intr": ic, "size": (uc.width, uc.height),
                    "img_path": u_dir / "images" / fnm,
                    "ground_path": u_dir / "sem_road" / fnm,
                    "mask_path": u_dir / "masks_brush" / fnm,
                })
            write_rgba_brush_view(
                u_dir / "images" / fnm,
                u_dir / "alpha_sky" / fnm,
                u_dir / "masks_brush" / fnm,
                fnm,
                g_bgr,
            )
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

    expected_total_12fps = sum(len(c["frames"]) for c in manifest["cameras"].values())
    if rec_fused.num_reg_images() != expected_total_12fps or len(atlas_views) != expected_total_12fps:
        raise RuntimeError(f"12fps coverage gate failed: expected {expected_total_12fps}, got brush={rec_fused.num_reg_images()}, atlas={len(atlas_views)}")

    hp_aux_fin, _ = quick_road_highpass_map(aux_all_ncc_views, origin_ref, ex, ey, u, s_ncc_min, s_ncc_max, l_ncc_min, l_ncc_max, res_m=res_ncc)
    vis_align = np.zeros((*hp_front.shape, 3), dtype=np.uint8)
    vis_align[:, :, 1] = np.clip((hp_front + 25.0) * 4.0, 0, 255).astype(np.uint8)
    vis_align[:, :, 2] = np.clip((hp_aux_fin + 25.0) * 4.0, 0, 255).astype(np.uint8)
    vis_align[:, :, 0] = np.clip((hp_front + 25.0) * 1.8, 0, 255).astype(np.uint8)
    cv2.imwrite(str(fused_dir / "road_paint_alignment_4cam.jpg"), vis_align)

    accum_len_m = float(np.sum(np.linalg.norm(np.diff(ego_ground_raw, axis=0), axis=1)) / u)
    out_meta = {
        "version": "v4.0-12fps-4cam-24fps-chase",
        "timestamp_convention": manifest["timestamp_convention"],
        "mp4_container_pts_diagnostics": manifest["mp4_container_pts_diagnostics"],
        "vfov_deg": vfov_deg,
        "chase_rig_params": (
            {"mode": "v6_low_extrap", "chase_dist_m": args.chase_dist_m, "chase_height_m": args.chase_height_m, "pitch_down_deg": pitch_down_deg_val}
            if use_v6_rig else {"base_distance_m": 13.8, "elevation_deg": 14.2, "pitch_down_deg": 10.6, "approx_height_m": 4.28}
        ),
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
        "road_profile_dz_dl": [round(float(x), 5) for x in prof_dzdl],
        "mean_sky_rgb": manifest["mean_sky_rgb"],
        "undistorted_front_dir": str(undist_front / "images"),
        "camera_color_gains_bgr": {k: [round(float(x), 4) for x in v] for k, v in cam_color_gains.items()},
        "alignment": {
            "front_registered_12fps": len(front_reg),
            "front_speed_range_mps": [round(float(spd_f_mps.min()), 2), round(float(spd_f_mps.max()), 2)],
            "aux_cameras": {k: v["diagnostics"] for k, v in aux_results.items()},
            "expected_total_12fps_views": int(expected_total_12fps),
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
    print(f"[v4-02] ALL {expected_total_12fps} 12FPS RGBA VIEWS & 360 24FPS CHASE POSES EXPORTED!", flush=True)


if __name__ == "__main__":
    main()
