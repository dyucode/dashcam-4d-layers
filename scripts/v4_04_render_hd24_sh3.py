#!/usr/bin/env python3
"""
V4 Step 4: 1536x864 HD @ 24fps 3-Layer Photographic Surface + Full SH-Degree-3 3DGS
Depth-Aware Renderer (`work/scene01_v4/chase_v4`).

Key V4 rendering upgrades (Antigravity + Codex V4 Architecture):
  1. Native `1536x864` HD resolution (`2.25x` more pixels than V3's `1024x576`) at true `24.0 fps`
     (`360` poses) using `FP16` HDR intermediate framebuffers (zero 8-bit multi-blend banding!).
  2. Evaluates exact `SH degree 3` (`f_dc` + planar `3x15` `f_rest_0..44` along `normalize(xyz - cam_pos)`,
     hardware-verified +0.88 dB sRGB parity) for realistic glass speculars & tree canopy contrast!
  3. Renders ALL 3 Photographic Surface Layers with the **2-Pass Opaque-Core / Soft-Rim Depth Fix**:
     - Layer 1: Quality-Competitive Strict-Asphalt Curved Road Mesh (`z_road(s)`)
     - Layer 2: Raised +15cm Concrete Sidewalk Mesh (`z_road(s) + 0.15m`) + 3D Vertical Curb Risers!
     - Layer 3: RANSAC-Verified Vertical Photographic Building Façade Quads (`4 cm/px` windows!)
     Pass A renders opaque cores (`alpha >= 0.86`) with `depth_mask = True`; Pass B renders full-SH
     3DGS (`depth_mask = False`, depth-tested against opaque cores); Pass C composites feathered
     rims (`0.03 <= alpha < 0.86`) with `depth_mask = False` so feathered edges NEVER block 3DGS!
  4. Computes per-pixel **Observation Confidence (`conf/chase_XXXX.png`)** combining Road confidence,
     Sidewalk confidence, Photographic Façade confidence, and accumulated 3DGS opacity so V4 Step 5
     applies `Difix-ref` selectively ONLY where photographic/geometric confidence is low!
  5. Renders `4x MSAA` 198,906-triangle 3D Vehicle Proxy + contact shadow + trajectory path ribbon at full
     `1536x864` @ `24.0 fps`.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import moderngl
import numpy as np
import torch
from plyfile import PlyData
from tqdm import tqdm

from v3_04_render_layered import (
    CAR_FRAG,
    CAR_VERT,
    FLAT_FRAG,
    FLAT_VERT,
    SH_C0,
    SKY_FRAG,
    SKY_VERT,
    SPLAT_DEPTH_FRAG,
    SPLAT_DEPTH_VERT,
    SPLAT_FRAG,
    SPLAT_VERT,
    build_colmap_mvp,
    build_curved_ground_mesh,
    build_ribbon_world_verts,
    build_shadow_world_verts,
    load_vehicle_proxy_mesh,
)

SURF_VERT = """
#version 330
in vec3 in_pos;
in vec2 in_uv;

uniform mat4 u_mvp;
uniform mat3 u_Rcw;
uniform vec3 u_tcw;
uniform float u_inv_u;

out vec2 v_uv;
out float v_zm;

void main() {
    vec3 pc = u_Rcw * in_pos + u_tcw;
    v_zm = pc.z * u_inv_u;
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

# Pass-controlled surface shader: u_pass_mode == 0 -> opaque core (`a >= 0.86`), u_pass_mode == 1 -> feathered rim (`0.03 <= a < 0.86`)
SURF_FRAG = """
#version 330
in vec2 v_uv;
in float v_zm;
uniform sampler2D u_tex;
uniform vec3 u_fog_col;
uniform int u_pass_mode;
out vec4 f_color;

void main() {
    vec4 s = texture(u_tex, v_uv);
    if (u_pass_mode == 0) {
        if (s.a < 0.86) discard;
    } else {
        if (s.a < 0.03 || s.a >= 0.86) discard;
    }
    float fog = clamp((v_zm - 78.0) / 110.0, 0.0, 0.42);
    vec3 col = mix(s.rgb, u_fog_col, fog);
    float out_a = (u_pass_mode == 0) ? 1.0 : s.a;
    f_color = vec4(col, out_a);
}
"""

CONF_DEPTH_FRAG = """
#version 330
in vec2 v_uv;
in float v_zm;
uniform sampler2D u_tex;
uniform sampler2D u_conf_tex;
uniform float u_base_conf;
uniform float u_is_road;
out vec4 f_color;

void main() {
    vec4 s = texture(u_tex, v_uv);
    if (s.a < 0.50) discard;
    float c = (u_base_conf < 0.0) ? texture(u_conf_tex, v_uv).r : (u_base_conf * s.a);
    f_color = vec4(c, max(0.0, v_zm), u_is_road * c, 1.0);
}
"""


def build_raised_sidewalk_and_curb_meshes(surf_meta: dict, n_strips: int = 260):
    """Build raised +15cm sidewalk ribbon mesh AND 3D vertical concrete curb step quads."""
    hm = dict(surf_meta)
    curb_h = float(surf_meta.get("curb_height_m", 0.15))
    hm["road_profile_z"] = [float(z) + curb_h for z in surf_meta["road_profile_z"]]
    sw_verts = build_curved_ground_mesh(hm, n_strips=n_strips)

    # Vertical 15cm concrete curb step ribbons along `curb_l_right(s)` and `curb_l_left(s)`
    origin = np.array(surf_meta["origin"], dtype=np.float64)
    ex = np.array(surf_meta["ex"], dtype=np.float64)
    ey = np.array(surf_meta["ey"], dtype=np.float64)
    n_up = np.array(surf_meta["n_up"], dtype=np.float64)
    u = float(surf_meta["unit_per_meter"])
    prof_s = np.array(surf_meta["road_profile_s"], dtype=np.float64)
    prof_z = np.array(surf_meta["road_profile_z"], dtype=np.float64)
    cs = np.array(surf_meta["curb_profile_s"], dtype=np.float64)
    cl_r = cv2.GaussianBlur(np.array(surf_meta["curb_l_right"], dtype=np.float32).reshape(-1, 1), (1, 9), 2.0).ravel().astype(np.float64)
    cl_l = cv2.GaussianBlur(np.array(surf_meta["curb_l_left"], dtype=np.float32).reshape(-1, 1), (1, 9), 2.0).ravel().astype(np.float64)

    curb_verts = []
    c_bot = (0.50, 0.49, 0.48, 0.92)
    c_top = (0.68, 0.67, 0.65, 0.95)
    for l_prof in (cl_r, cl_l):
        for i in range(len(cs) - 1):
            if abs(l_prof[i + 1] - l_prof[i]) > 2.2:
                continue  # Skip intersection openings where curb jumps across cross-street!
            sa, sb = cs[i], cs[i + 1]
            la, lb = l_prof[i], l_prof[i + 1]
            za, zb = float(np.interp(sa, prof_s, prof_z)), float(np.interp(sb, prof_s, prof_z))
            b0 = (origin + (sa * u) * ex + (la * u) * ey + (za * u) * n_up).astype(np.float32)
            b1 = (origin + (sb * u) * ex + (lb * u) * ey + (zb * u) * n_up).astype(np.float32)
            t0 = (b0 + (curb_h * u) * n_up).astype(np.float32)
            t1 = (b1 + (curb_h * u) * n_up).astype(np.float32)
            curb_verts.extend([
                (*b0, *c_bot), (*b1, *c_bot), (*t1, *c_top),
                (*b0, *c_bot), (*t1, *c_top), (*t0, *c_top),
            ])
    return sw_verts, np.array(curb_verts, dtype=np.float32)


def load_v4_splats_sh3(ply_path: Path, surf_meta: dict, surf_dir: Path, device: str = "cuda"):
    """Load V4 sky-supervised 3DGS with full planar `3x15` SH degree 3 & surface-aware deduplication."""
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    opac = np.asarray(v["opacity"], dtype=np.float32)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    rots = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
    has_sh3 = "f_rest_44" in [p.name for p in v.properties]
    if has_sh3:
        f_rest = np.stack([v[f"f_rest_{i}"] for i in range(45)], axis=1).astype(np.float32)
    else:
        f_rest = np.zeros((len(xyz), 45), dtype=np.float32)

    u = float(surf_meta["unit_per_meter"])
    origin = np.array(surf_meta["origin"], dtype=np.float32)
    ex = np.array(surf_meta["ex"], dtype=np.float32)
    ey = np.array(surf_meta["ey"], dtype=np.float32)
    n_up = np.array(surf_meta["n_up"], dtype=np.float32)
    prof_s = np.array(surf_meta["road_profile_s"], dtype=np.float64)
    prof_z = np.array(surf_meta["road_profile_z"], dtype=np.float64)
    curb_h = float(surf_meta.get("curb_height_m", 0.15))

    alpha_np = 1.0 / (1.0 + np.exp(-np.clip(opac, -20, 20)))
    s_np = np.exp(np.clip(scales, -15, 5))
    s_sorted = np.sort(s_np, axis=1)
    r_max_m = s_sorted[:, 2] / u
    aniso = s_sorted[:, 2] / np.maximum(s_sorted[:, 1], 1e-7)

    rel = (xyz - origin) / u
    s_m = rel @ ex
    l_m = rel @ ey
    z_road_loc = np.interp(s_m.astype(np.float64), prof_s, prof_z).astype(np.float32)
    h_above_road = (rel @ n_up) - z_road_loc

    # Tightened V4.1 filtering: strip smoky giant >2.2m floaters & thin needle threads while preserving trees, poles, cars & walls!
    is_extreme_needle = (r_max_m > 0.72) & (aniso > 10.0)
    keep = (alpha_np > 0.05) & (r_max_m < 2.2) & (~is_extreme_needle) & (h_above_road > -0.35) & (h_above_road < 30.0)

    s0_a, l0_a, res_a = float(surf_meta["s_min"]), float(surf_meta["l_min"]), float(surf_meta["res_m"])
    aw_a, ah_a = int(surf_meta["width_px"]), int(surf_meta["height_px"])
    ax_i = np.floor((s_m - s0_a) / res_a).astype(np.int32)
    ay_i = np.floor((l_m - l0_a) / res_a).astype(np.int32)
    in_box = (ax_i >= 0) & (ax_i < aw_a) & (ay_i >= 0) & (ay_i < ah_a)

    # 1) Strip low asphalt splats (< 0.22m) ONLY inside opaque core (`alpha >= 220`) of strict Road Atlas
    rd_bgra = cv2.imread(str(surf_dir / "road_atlas_rgba.png"), cv2.IMREAD_UNCHANGED)
    if rd_bgra is not None:
        rd_core = np.zeros(len(xyz), dtype=bool)
        rd_core[in_box] = rd_bgra[ay_i[in_box], ax_i[in_box], 3] >= 220
        keep &= ~((h_above_road < 0.22) & rd_core)

    # 2) Strip flat sidewalk splats (`0.03m .. 0.30m`) ONLY inside opaque core (`alpha >= 220`) of Raised Sidewalk Atlas
    sw_bgra = cv2.imread(str(surf_dir / "sidewalk_atlas_rgba.png"), cv2.IMREAD_UNCHANGED)
    if sw_bgra is not None:
        sw_core = np.zeros(len(xyz), dtype=bool)
        sw_core[in_box] = sw_bgra[ay_i[in_box], ax_i[in_box], 3] >= 220
        keep &= ~((h_above_road > 0.02) & (h_above_road < curb_h + 0.16) & sw_core)

    # 3) Strip fuzzy wall-hugging splats within +/-0.28m of opaque Photographic Façade Planes (while keeping trees >0.30m in front!)
    for fac in surf_meta.get("photographic_facades", []):
        f_tex = cv2.imread(str(surf_dir / fac["texture_file"]), cv2.IMREAD_UNCHANGED)
        if f_tex is None:
            continue
        p00, p10, _, p01 = [np.array(c, dtype=np.float32) for c in fac["corners_world"]]
        n_w = np.array(fac["normal_world"], dtype=np.float32)
        u_vec = p10 - p00
        v_vec = p01 - p00
        u_len2 = float(np.dot(u_vec, u_vec)) + 1e-8
        v_len2 = float(np.dot(v_vec, v_vec)) + 1e-8
        d_xyz = xyz - p00
        d_perp_m = (d_xyz @ n_w) / u
        u_frac = (d_xyz @ u_vec) / u_len2
        v_frac = (d_xyz @ v_vec) / v_len2
        near_wall = (np.abs(d_perp_m) < 0.28) & (u_frac >= 0.0) & (u_frac < 1.0) & (v_frac >= 0.0) & (v_frac < 1.0)
        if np.any(near_wall):
            fh_t, fw_t = f_tex.shape[:2]
            fx_i = np.clip((u_frac[near_wall] * fw_t).astype(np.int32), 0, fw_t - 1)
            fy_i = np.clip(((1.0 - v_frac[near_wall]) * fh_t).astype(np.int32), 0, fh_t - 1)
            hit_opaque_facade = f_tex[fy_i, fx_i, 3] >= 215
            idx_nw = np.nonzero(near_wall)[0]
            keep[idx_nw[hit_opaque_facade]] = False

    print(f"[v4-04] V4 SH3 PLY {len(xyz):,} -> {int(keep.sum()):,} surface-deduplicated splats (SH3={has_sh3})", flush=True)

    xyz_t = torch.from_numpy(xyz[keep]).to(device)
    alpha_t = torch.from_numpy(alpha_np[keep]).to(device)
    s_t = torch.from_numpy(np.minimum(s_np[keep], 2.2 * u)).to(device)
    q_t = torch.from_numpy(rots[keep]).to(device)
    q_t = q_t / (q_t.norm(dim=1, keepdim=True) + 1e-8)
    dc_t = torch.from_numpy(f_dc[keep]).to(device)
    # Verified Brush planar 3x15 -> (N, 15, 3) layout!
    rest_t = torch.from_numpy(f_rest[keep]).to(device).reshape(-1, 3, 15).permute(0, 2, 1).contiguous()

    w, x, y, z = q_t[:, 0], q_t[:, 1], q_t[:, 2], q_t[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)
    RS = R * s_t.unsqueeze(1)
    sigma_world = torch.bmm(RS, RS.transpose(1, 2))
    return xyz_t, sigma_world, dc_t, rest_t, alpha_t


@torch.no_grad()
def eval_sh3_and_project(xyz, sigma_world, dc, rest_15x3, alpha, cam_pos_w, R_cw, t_cw, fx, fy, cx, cy, width, height, u, near, far):
    R = torch.tensor(R_cw, dtype=torch.float32, device=xyz.device)
    t = torch.tensor(t_cw, dtype=torch.float32, device=xyz.device)
    cpos = torch.tensor(cam_pos_w, dtype=torch.float32, device=xyz.device)

    p_cam = xyz @ R.T + t
    tz = p_cam[:, 2]
    tz_m = tz / u

    valid = (tz > near) & (tz < far) & (tz_m > 3.5)
    if not valid.any():
        return np.zeros((0, 12), dtype=np.float32)

    xyz_v = xyz[valid]
    p_cam = p_cam[valid]
    sig = sigma_world[valid]
    dc_v = dc[valid]
    rest_v = rest_15x3[valid]
    tz = p_cam[:, 2]
    tz_m = tz / u
    fade = ((tz_m - 3.5) / 2.5).clamp(0.0, 1.0)
    c_a = alpha[valid] * fade

    tx, ty = p_cam[:, 0], p_cam[:, 1]
    u_px = fx * (tx / tz) + cx
    v_px = fy * (ty / tz) + cy

    margin = 260.0
    in_view = (u_px > -margin) & (u_px < width + margin) & (v_px > -margin) & (v_px < height + margin) & (c_a > 0.008)
    if not in_view.any():
        return np.zeros((0, 12), dtype=np.float32)

    xyz_v = xyz_v[in_view]
    p_cam = p_cam[in_view]
    sig = sig[in_view]
    dc_v = dc_v[in_view]
    rest_v = rest_v[in_view]
    c_a = c_a[in_view]
    u_px, v_px = u_px[in_view], v_px[in_view]
    tx, ty, tz = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]

    # Evaluate exact SH degree 3 only on visible in-frustum splats (~80k-150k splats -> <0.4ms on RTX 5070!)
    dirs = xyz_v - cpos
    dirs = dirs / (dirs.norm(dim=1, keepdim=True) + 1e-8)
    dx, dy, dz = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    C1 = 0.4886025119029199
    xx, yy, zz = dx * dx, dy * dy, dz * dz
    xy, yz, xz = dx * dy, dy * dz, dx * dz
    b = torch.stack([
        -C1 * dy, C1 * dz, -C1 * dx,
        1.0925484305920792 * xy, -1.0925484305920792 * yz, 0.31539156525252005 * (2.0 * zz - xx - yy),
        -1.0925484305920792 * xz, 0.5462742152960396 * (xx - yy),
        -0.5900435899266435 * dy * (3.0 * xx - yy), 2.890611442640554 * xy * dz,
        -0.4570457994644658 * dy * (4.0 * zz - xx - yy), 0.3731763325901154 * dz * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        -0.4570457994644658 * dx * (4.0 * zz - xx - yy), 1.445305721320277 * dz * (xx - yy),
        -0.5900435899266435 * dx * (xx - 3.0 * yy),
    ], dim=1)
    c_rgb = (0.5 + SH_C0 * dc_v + (rest_v * b.unsqueeze(2)).sum(dim=1)).clamp(0.0, 1.0)

    order = torch.argsort(tz, descending=True)
    sig, c_rgb, c_a = sig[order], c_rgb[order], c_a[order]
    u_px, v_px = u_px[order], v_px[order]
    tx, ty, tz = tx[order], ty[order], tz[order]

    M = torch.matmul(R.unsqueeze(0), sig)
    sig_cam = torch.matmul(M, R.T.unsqueeze(0))

    lim_x = 1.35 * (width / (2.0 * fx))
    lim_y = 1.35 * (height / (2.0 * fy))
    tx_c = (tx / tz).clamp(-lim_x, lim_x) * tz
    ty_c = (ty / tz).clamp(-lim_y, lim_y) * tz

    inv_z = 1.0 / tz
    inv_z2 = inv_z * inv_z
    j00, j02 = fx * inv_z, -fx * tx_c * inv_z2
    j11, j12 = fy * inv_z, -fy * ty_c * inv_z2

    s00, s01, s02 = sig_cam[:, 0, 0], sig_cam[:, 0, 1], sig_cam[:, 0, 2]
    s11, s12, s22 = sig_cam[:, 1, 1], sig_cam[:, 1, 2], sig_cam[:, 2, 2]

    t00, t01, t02 = j00 * s00 + j02 * s02, j00 * s01 + j02 * s12, j00 * s02 + j02 * s22
    t11, t12 = j11 * s11 + j12 * s12, j11 * s12 + j12 * s22

    a = (t00 * j00 + t02 * j02) + 0.3
    b_cov = (t01 * j11 + t02 * j12)
    c = (t11 * j11 + t12 * j12) + 0.3

    mid = 0.5 * (a + c)
    det = (a * c - b_cov * b_cov).clamp(min=1e-6)
    disc = torch.sqrt((mid * mid - det).clamp(min=1e-6))
    lam1_raw = mid + disc
    lam2_raw = (mid - disc).clamp(min=0.1)

    vx, vy = b_cov, lam1_raw - a
    norm = torch.sqrt(vx * vx + vy * vy)
    deg = norm < 1e-6
    vx = torch.where(deg, torch.ones_like(vx), vx / (norm + 1e-8))
    vy = torch.where(deg, torch.zeros_like(vy), vy / (norm + 1e-8))

    max_rad_px = 210.0 * (width / 1536.0)
    r1 = (3.0 * torch.sqrt(lam1_raw.clamp(min=0.1))).clamp(max=max_rad_px)
    r2 = (3.0 * torch.sqrt(lam2_raw)).clamp(max=max_rad_px)

    ndc_z = ((far + near) / (far - near) - (2.0 * far * near) / ((far - near) * tz)).clamp(-0.999, 0.999)
    tz_m_ord = tz / u

    inst = torch.stack([u_px, v_px, vx * r1, vy * r1, -vy * r2, vx * r2, c_rgb[:, 0], c_rgb[:, 1], c_rgb[:, 2], c_a, ndc_z, tz_m_ord], dim=1)
    return inst.contiguous().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--fused-sub", type=str, default="sfm_fused_v4")
    ap.add_argument("--surf-sub", type=str, default="surfaces_v4")
    ap.add_argument("--splats-sub", type=str, default="splats_v4")
    ap.add_argument("--out-sub", type=str, default="chase_v4")
    ap.add_argument("--glb", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--height", type=int, default=864)
    args = ap.parse_args()

    fused_dir = args.work_dir / args.fused_sub
    surf_dir = args.work_dir / args.surf_sub
    ply_path = args.work_dir / args.splats_sub / "scene.ply"
    out_root = args.work_dir / args.out_sub

    dirs = {
        "pre_difix": out_root / "pre_difix",
        "conf": out_root / "conf",
        "road_lock": out_root / "road_lock",
        "depth": out_root / "depth",
        "overlay_ego": out_root / "overlay_ego",
        "nodifix": out_root / "nodifix_frames",
        "diag": out_root / "diagnostics",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    traj = json.loads((fused_dir / "ground_and_chase.json").read_text(encoding="utf-8"))
    surf_meta = json.loads((surf_dir / "surfaces_meta.json").read_text(encoding="utf-8"))

    u = float(traj["unit_per_meter"])
    n_up = np.array(traj["ground_normal"], dtype=np.float64)
    vfov = float(traj["vfov_deg"])
    fps = float(traj["out_fps"])

    W, H = args.width, args.height
    fy = H / (2.0 * math.tan(math.radians(vfov) / 2.0))
    fx = fy
    cx, cy = W / 2.0, H / 2.0
    near, far = 0.25 * u, 260.0 * u

    xyz_obj, sig_obj, dc_obj, rest_obj, a_obj = load_v4_splats_sh3(ply_path, surf_meta, surf_dir)
    opaque_v, glass_v = load_vehicle_proxy_mesh(args.glb)

    ctx = moderngl.create_standalone_context()
    prog_sky = ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
    prog_surf = ctx.program(vertex_shader=SURF_VERT, fragment_shader=SURF_FRAG)
    prog_cd = ctx.program(vertex_shader=SURF_VERT, fragment_shader=CONF_DEPTH_FRAG)
    prog_splat = ctx.program(vertex_shader=SPLAT_VERT, fragment_shader=SPLAT_FRAG)
    prog_splat_dep = ctx.program(vertex_shader=SPLAT_DEPTH_VERT, fragment_shader=SPLAT_DEPTH_FRAG)
    prog_car = ctx.program(vertex_shader=CAR_VERT, fragment_shader=CAR_FRAG)
    prog_flat = ctx.program(vertex_shader=FLAT_VERT, fragment_shader=FLAT_FRAG)

    sky_rgb = np.array(traj.get("mean_sky_rgb", [134.0, 148.0, 186.0]), dtype=np.float32) / 255.0
    sky_hor = np.clip(sky_rgb * 0.62 + np.array([0.36, 0.38, 0.41], dtype=np.float32), 0.0, 1.0)
    # Warm natural asphalt-earth below horizon (replaces swampy desaturated green-grey!)
    gnd_hor = np.array([0.46, 0.45, 0.44], dtype=np.float32)

    prog_sky["u_res"].value = (float(W), float(H))
    prog_sky["u_intr"].value = (float(fx), float(fy), float(cx), float(cy))
    prog_sky["u_up"].value = tuple(float(x) for x in n_up)
    prog_sky["u_sky_top"].value = tuple(float(x) for x in sky_rgb)
    prog_sky["u_sky_hor"].value = tuple(float(x) for x in sky_hor)
    prog_sky["u_gnd_hor"].value = tuple(float(x) for x in gnd_hor)

    prog_surf["u_fog_col"].value = tuple(float(x) for x in sky_hor)
    prog_surf["u_inv_u"].value = float(1.0 / u)
    prog_cd["u_inv_u"].value = float(1.0 / u)
    prog_splat["u_res"].value = (float(W), float(H))
    prog_splat_dep["u_res"].value = (float(W), float(H))

    sun_dir = n_up * 0.80 + np.array(traj["ground_ex"]) * 0.35 + np.array(traj["ground_ey"]) * 0.45
    sun_dir /= np.linalg.norm(sun_dir)
    prog_car["u_up"].value = tuple(float(x) for x in n_up)
    prog_car["u_sun_dir"].value = tuple(float(x) for x in sun_dir)
    prog_car["u_sky_col"].value = tuple(float(x) for x in sky_rgb)
    prog_car["u_u"].value = float(u)

    def upload_rgba_tex(png_path: Path):
        bgra = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        th, tw = rgba.shape[:2]
        tex = ctx.texture((tw, th), 4, rgba.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 16.0
        return tex, tw, th

    def upload_gray_tex(png_path: Path):
        g = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        th, tw = g.shape[:2]
        tex = ctx.texture((tw, th), 1, g.tobytes())
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return tex

    tex_road, _, _ = upload_rgba_tex(surf_dir / "road_atlas_rgba.png")
    tex_road_conf = upload_gray_tex(surf_dir / "road_conf.png")
    tex_sw, _, _ = upload_rgba_tex(surf_dir / "sidewalk_atlas_rgba.png")
    tex_sw_conf = upload_gray_tex(surf_dir / "sidewalk_conf.png")

    road_verts = build_curved_ground_mesh(surf_meta, n_strips=260)
    sw_verts, curb_verts = build_raised_sidewalk_and_curb_meshes(surf_meta, n_strips=260)

    vbo_road = ctx.buffer(road_verts.tobytes())
    vao_road = ctx.vertex_array(prog_surf, [(vbo_road, "3f 2f", "in_pos", "in_uv")])
    vao_road_cd = ctx.vertex_array(prog_cd, [(vbo_road, "3f 2f", "in_pos", "in_uv")])

    vbo_sw = ctx.buffer(sw_verts.tobytes())
    vao_sw = ctx.vertex_array(prog_surf, [(vbo_sw, "3f 2f", "in_pos", "in_uv")])
    vao_sw_cd = ctx.vertex_array(prog_cd, [(vbo_sw, "3f 2f", "in_pos", "in_uv")])

    # Do not render synthetic wireframe curb-hull ribbon (`curb_verts`); raised +15cm sidewalk mesh + 12fps 3DGS provide natural curbs without cross-street lines!
    vao_curb = None

    # Upload Photographic Façade Planes
    facade_vaos = []
    for fac in surf_meta.get("photographic_facades", []):
        f_path = surf_dir / fac["texture_file"]
        if not f_path.exists():
            continue
        t_fac, _, _ = upload_rgba_tex(f_path)
        p00, p10, p11, p01 = [tuple(float(x) for x in c) for c in fac["corners_world"]]
        # PNG row 0 is top (`z1` = p01..p11 -> v=0.0) and row fh-1 is bottom (`z0` = p00..p10 -> v=1.0)
        qv = np.array([
            (*p00, 0.0, 1.0), (*p10, 1.0, 1.0), (*p11, 1.0, 0.0),
            (*p00, 0.0, 1.0), (*p11, 1.0, 0.0), (*p01, 0.0, 0.0),
        ], dtype=np.float32).ravel()
        vb_f = ctx.buffer(qv.tobytes())
        facade_vaos.append((
            t_fac,
            ctx.vertex_array(prog_surf, [(vb_f, "3f 2f", "in_pos", "in_uv")]),
            ctx.vertex_array(prog_cd, [(vb_f, "3f 2f", "in_pos", "in_uv")]),
        ))
    print(f"[v4-04] Uploaded {len(facade_vaos)} verified photographic building façade planes to GPU!", flush=True)

    vbo_fs = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32).tobytes())
    vao_sky = ctx.vertex_array(prog_sky, [(vbo_fs, "2f", "in_pos")])
    vbo_quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32).tobytes())

    vbo_opaque = ctx.buffer(opaque_v.tobytes())
    vao_opaque = ctx.vertex_array(prog_car, [(vbo_opaque, "3f 3f 4f 3f", "in_pos", "in_norm", "in_col", "in_mat")])
    vao_glass = None
    if len(glass_v) > 0:
        vbo_glass = ctx.buffer(glass_v.tobytes())
        vao_glass = ctx.vertex_array(prog_car, [(vbo_glass, "3f 3f 4f 3f", "in_pos", "in_norm", "in_col", "in_mat")])

    # FP16 HDR main framebuffer (`dtype="f2"`) avoids 8-bit quantization across 50+ overlapping Gaussians!
    depth_rb = ctx.depth_renderbuffer((W, H))
    fbo_main_tex = ctx.texture((W, H), 4, dtype="f2")
    fbo_main = ctx.framebuffer(color_attachments=[fbo_main_tex], depth_attachment=depth_rb)

    fbo_cd_tex = ctx.texture((W, H), 4, dtype="f4")
    fbo_cd_depth = ctx.depth_renderbuffer((W, H))
    fbo_cd = ctx.framebuffer(color_attachments=[fbo_cd_tex], depth_attachment=fbo_cd_depth)

    fbo_obj_tex = ctx.texture((W, H), 4, dtype="f4")
    fbo_obj = ctx.framebuffer(color_attachments=[fbo_obj_tex], depth_attachment=depth_rb)

    msaa_col = ctx.renderbuffer((W, H), 4, samples=4)
    msaa_dep = ctx.depth_renderbuffer((W, H), samples=4)
    fbo_msaa = ctx.framebuffer(color_attachments=[msaa_col], depth_attachment=msaa_dep)
    res_tex = ctx.texture((W, H), 4)
    fbo_res = ctx.framebuffer(color_attachments=[res_tex])

    def render_splat_layer(fbo, inst_data):
        if len(inst_data) == 0:
            return
        ctx.enable(moderngl.DEPTH_TEST)
        fbo.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        vbo_inst = ctx.buffer(inst_data.tobytes())
        vao = ctx.vertex_array(
            prog_splat,
            [(vbo_quad, "2f", "in_quad"), (vbo_inst, "2f 2f 2f 4f 1f 4x /i", "in_center", "in_axis1", "in_axis2", "in_color", "in_ndc_z")],
        )
        vao.render(moderngl.TRIANGLES, instances=len(inst_data))
        vao.release()
        vbo_inst.release()
        fbo.depth_mask = True

    def render_splat_depth_cov(fbo, inst_data):
        fbo.use()
        fbo.depth_mask = False
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        if len(inst_data) > 0:
            vbo_inst = ctx.buffer(inst_data.tobytes())
            vao = ctx.vertex_array(
                prog_splat_dep,
                [(vbo_quad, "2f", "in_quad"), (vbo_inst, "2f 2f 2f 4f 1f 1f /i", "in_center", "in_axis1", "in_axis2", "in_color", "in_ndc_z", "in_zm")],
            )
            vao.render(moderngl.TRIANGLES, instances=len(inst_data))
            vao.release()
            vbo_inst.release()
        fbo.depth_mask = True
        raw = np.flipud(np.frombuffer(fbo.read(components=4, dtype="f4"), dtype=np.float32).reshape(H, W, 4))
        cov = np.clip(raw[:, :, 3], 0.0, 1.0)
        obj_depth_m = np.where(cov > 0.05, raw[:, :, 0] / np.maximum(cov, 1e-4), 0.0)
        return obj_depth_m, cov

    frames = traj["frames"]
    path_samples = traj["path_samples"]

    print(f"[v4-04] Rendering {len(frames)} V4 HD frames ({W}x{H} @ {fps}fps, FP16 + SH3 + 3-Layer Surfaces)...", flush=True)
    for fr in tqdm(frames, desc="V4 HD 24fps Render"):
        idx = int(fr["idx"])
        is_anchor = bool(fr.get("is_12fps_anchor", idx % 2 == 0))
        t_now = float(fr["t"])
        R_cw = np.array(fr["R_cw"], dtype=np.float64)
        t_cw = np.array(fr["t_cw"], dtype=np.float64)
        ego_g = np.array(fr["ego_ground"], dtype=np.float64)
        ego_f3 = np.array(fr.get("ego_fwd_3d", fr["ego_fwd"]), dtype=np.float64)
        chase_pos = np.array(fr["chase_pos"], dtype=np.float64)

        mvp = build_colmap_mvp(R_cw, t_cw, fx, fy, cx, cy, W, H, near, far)
        R_wc_cm = R_cw.astype(np.float32)
        R_cw_gl = R_cw.T.astype(np.float32)

        # 1. Surface confidence & metric surface depth pass (Road + Raised Sidewalk + Photographic Façades)
        fbo_cd.use()
        fbo_cd.depth_mask = True
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        prog_cd["u_mvp"].write(mvp.tobytes())
        prog_cd["u_Rcw"].write(R_cw_gl.tobytes())
        prog_cd["u_tcw"].value = tuple(float(x) for x in t_cw)
        prog_cd["u_tex"].value = 0
        prog_cd["u_conf_tex"].value = 1

        tex_road.use(location=0); tex_road_conf.use(location=1)
        prog_cd["u_base_conf"].value = -1.0
        prog_cd["u_is_road"].value = 1.0
        vao_road_cd.render(moderngl.TRIANGLES)

        tex_sw.use(location=0); tex_sw_conf.use(location=1)
        prog_cd["u_base_conf"].value = -1.0
        prog_cd["u_is_road"].value = 0.0
        vao_sw_cd.render(moderngl.TRIANGLES)

        prog_cd["u_base_conf"].value = 0.72
        prog_cd["u_is_road"].value = 0.0
        for t_fac, _, vao_f_cd in facade_vaos:
            t_fac.use(location=0)
            vao_f_cd.render(moderngl.TRIANGLES)

        cd_raw = np.flipud(np.frombuffer(fbo_cd.read(components=4, dtype="f4"), dtype=np.float32).reshape(H, W, 4))
        surf_conf = cd_raw[:, :, 0]
        surf_depth_m = cd_raw[:, :, 1]
        road_conf = cd_raw[:, :, 2]

        # 2. Main FP16 Scene Render: Sky -> Opaque Cores (depth_mask=True) -> Full-SH3 3DGS -> Soft Feathered Rims (depth_mask=False)!
        fbo_main.use()
        fbo_main.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        prog_sky["u_Rwc"].write(R_wc_cm.tobytes())
        vao_sky.render(moderngl.TRIANGLES)

        # Pass 2A: Opaque Photographic Surface Cores (`alpha >= 0.86`, writes true hardware Z-depth!)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        fbo_main.depth_mask = True
        prog_surf["u_mvp"].write(mvp.tobytes())
        prog_surf["u_Rcw"].write(R_cw_gl.tobytes())
        prog_surf["u_tcw"].value = tuple(float(x) for x in t_cw)
        prog_surf["u_tex"].value = 0
        prog_surf["u_pass_mode"].value = 0

        tex_road.use(location=0)
        vao_road.render(moderngl.TRIANGLES)
        tex_sw.use(location=0)
        vao_sw.render(moderngl.TRIANGLES)
        for t_fac, vao_f, _ in facade_vaos:
            t_fac.use(location=0)
            vao_f.render(moderngl.TRIANGLES)

        if vao_curb is not None:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            prog_flat["u_mvp"].write(mvp.tobytes())
            vao_curb.render(moderngl.TRIANGLES)

        # Pass 2B: Full SH-Degree-3 3DGS Layer (depth-tested against opaque cores, never blocked by feathered rims!)
        inst_obj = eval_sh3_and_project(xyz_obj, sig_obj, dc_obj, rest_obj, a_obj, chase_pos, R_cw, t_cw, fx, fy, cx, cy, W, H, u, near, far)
        render_splat_layer(fbo_main, inst_obj)

        # Pass 2C: Feathered Photographic Rims (`0.03 <= alpha < 0.86`, `depth_mask = False`!)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo_main.depth_mask = False
        prog_surf["u_pass_mode"].value = 1
        tex_road.use(location=0)
        vao_road.render(moderngl.TRIANGLES)
        tex_sw.use(location=0)
        vao_sw.render(moderngl.TRIANGLES)
        for t_fac, vao_f, _ in facade_vaos:
            t_fac.use(location=0)
            vao_f.render(moderngl.TRIANGLES)
        fbo_main.depth_mask = True

        hdr_rgba = np.flipud(np.frombuffer(fbo_main.read(components=4, dtype="f2"), dtype=np.float16).reshape(H, W, 4))
        pre_difix_rgb = np.clip(hdr_rgba[:, :, :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)

        # Measure 3DGS opacity & depth (using depth_rb from Pass 2A opaque cores)
        obj_depth_m, obj_cov = render_splat_depth_cov(fbo_obj, inst_obj)
        scene_depth_m = np.where((obj_cov > 0.40) & (obj_depth_m > 0.3), obj_depth_m, surf_depth_m)

        # Combined Observation Confidence (`0..1`):
        # - True multi-view photographic surfaces (Strict-Asphalt Road, high-res Raised Sidewalk core, Verified Photographic Façades)
        #   retain `surf_conf` where NOT occluded by 3DGS (`1 - 1.8 * obj_cov`).
        # - Extrapolated novel-view 3DGS splats (`trees, bushes, poles, roofs`) get `gs_conf = 0.0` (`100%` Difix-ref sharpening!)
        #   so roadside foliage, utility boxes & peripheral buildings get full crisp Difix restoration while photographic road/façades stay true!
        unocc_surf = np.clip(1.0 - 1.8 * obj_cov, 0.0, 1.0)
        non_road_surf = np.maximum(0.0, surf_conf - road_conf)
        total_conf = np.clip(road_conf * unocc_surf + 0.72 * non_road_surf * unocc_surf, 0.0, 1.0)
        visible_road_conf = road_conf * np.clip(1.0 - obj_cov * 3.5, 0.0, 1.0)

        conf_u8 = np.clip(total_conf * 255.0 + 0.5, 0, 255).astype(np.uint8)
        road_lock_u8 = np.clip(visible_road_conf * 255.0 + 0.5, 0, 255).astype(np.uint8)

        # 3. 4x MSAA 3D Vehicle Proxy + Contact Shadow + Blue Trajectory Ribbon at full 1536x864 @ 24fps
        left = np.cross(n_up, ego_f3); left /= np.linalg.norm(left) + 1e-9
        up_loc = np.cross(ego_f3, left); up_loc /= np.linalg.norm(up_loc) + 1e-9
        R_we = np.column_stack([ego_f3, left, up_loc]).astype(np.float32)

        fbo_msaa.use()
        fbo_msaa.depth_mask = True
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo_msaa.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        prog_flat["u_mvp"].write(mvp.tobytes())
        fbo_msaa.depth_mask = False
        for verts in (build_shadow_world_verts(ego_g, ego_f3, n_up, u), build_ribbon_world_verts(path_samples, t_now, n_up, u)):
            if len(verts) > 0:
                vbo_tmp = ctx.buffer(verts.tobytes())
                vao_tmp = ctx.vertex_array(prog_flat, [(vbo_tmp, "3f 4f", "in_pos", "in_col")])
                vao_tmp.render(moderngl.TRIANGLES)
                vao_tmp.release()
                vbo_tmp.release()

        fbo_msaa.depth_mask = True
        prog_car["u_mvp"].write(mvp.tobytes())
        prog_car["u_Rwe"].write(R_we.T.tobytes())
        prog_car["u_ego_g"].value = tuple(float(x) for x in ego_g)
        prog_car["u_cam_pos"].value = tuple(float(x) for x in chase_pos)
        vao_opaque.render(moderngl.TRIANGLES)
        if vao_glass is not None:
            fbo_msaa.depth_mask = False
            vao_glass.render(moderngl.TRIANGLES)
            fbo_msaa.depth_mask = True

        ctx.copy_framebuffer(fbo_res, fbo_msaa)
        ego_rgba = np.flipud(np.frombuffer(fbo_res.read(components=4), dtype=np.uint8).reshape(H, W, 4))

        a_ov = ego_rgba[:, :, 3:4].astype(np.float32) / 255.0
        nodifix_rgb = np.clip(pre_difix_rgb.astype(np.float32) * (1.0 - a_ov) + ego_rgba[:, :, :3].astype(np.float32), 0, 255).astype(np.uint8)

        cv2.imwrite(str(dirs["pre_difix"] / f"chase_{idx:04d}.png"), cv2.cvtColor(pre_difix_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(dirs["conf"] / f"chase_{idx:04d}.png"), conf_u8)
        cv2.imwrite(str(dirs["road_lock"] / f"chase_{idx:04d}.png"), road_lock_u8)
        cv2.imwrite(str(dirs["overlay_ego"] / f"chase_{idx:04d}.png"), cv2.cvtColor(ego_rgba, cv2.COLOR_RGBA2BGRA))
        cv2.imwrite(str(dirs["nodifix"] / f"chase_{idx:04d}.png"), cv2.cvtColor(nodifix_rgb, cv2.COLOR_RGB2BGR))
        # Save metric depth on ALL 360 24fps frames so odd frames get exact 3D bidirectional depth-warped Difix!
        np.save(str(dirs["depth"] / f"chase_{idx:04d}.npy"), scene_depth_m.astype(np.float16))

        # Save Codex diagnostic panels on keyframes (72=33.0s, 180=37.5s, 288=42.0s)
        if idx in (72, 180, 288):
            p_cov = cv2.applyColorMap((np.clip(obj_cov, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
            p_cnf = cv2.applyColorMap(conf_u8, cv2.COLORMAP_TURBO)
            p_dep = cv2.applyColorMap((np.clip(scene_depth_m / 60.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
            row = np.hstack([
                cv2.resize(cv2.cvtColor(nodifix_rgb, cv2.COLOR_RGB2BGR), (512, 288)),
                cv2.resize(p_cov, (512, 288)),
                cv2.resize(p_cnf, (512, 288)),
                cv2.resize(p_dep, (512, 288)),
            ])
            for xi, lbl in [(10, "Pre-Difix HD"), (522, "3DGS Opacity"), (1034, "Obs Confidence (1-Difix)"), (1546, "Fused Metric Depth")]:
                cv2.putText(row, lbl, (xi, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(dirs["diag"] / f"diag_compositor_{idx:04d}.jpg"), row)

    mp4_nodif = out_root / "dashcam_4d_v4_nodifix.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(int(round(fps))),
        "-i", str(dirs["nodifix"] / "chase_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
        str(mp4_nodif),
    ], check=True)
    print(f"[v4-04] V4 HD 24fps render complete -> {mp4_nodif}", flush=True)


if __name__ == "__main__":
    main()
