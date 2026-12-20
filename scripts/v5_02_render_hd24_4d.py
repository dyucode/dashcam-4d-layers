#!/usr/bin/env python3
"""
V5 Step 2: 1536x864 HD @ 24fps 4D Dashcam 4D Layers Renderer (`work/<scene>/chase_v5`).
Combines V4.1's 3-Layer Photographic Surfaces + 12fps RGBA-Sky SH-Degree-3 3DGS with
V5's 4D Dynamic Moving Vehicles (color-matched 4x MSAA PBR 3D meshes + shadows) and
4D Dynamic Walking Pedestrians / Cyclists (metric ground-anchored RGBA sprites + shadows),
all hardware Z-depth occluded against foreground 3DGS trees, poles, buildings & ego ego vehicle!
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
    FLAT_FRAG,
    FLAT_VERT,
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
from v4_04_render_hd24_sh3 import (
    CONF_DEPTH_FRAG,
    SURF_FRAG,
    SURF_VERT,
    build_raised_sidewalk_and_curb_meshes,
    eval_sh3_and_project,
)

CAR_DYN_VERT = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec4 in_col;
in vec3 in_mat;

uniform mat4 u_mvp;
uniform mat3 u_Rwe;
uniform vec3 u_ego_g;
uniform vec3 u_scale_xyz;
uniform float u_u;
uniform mat3 u_Rcw;
uniform vec3 u_tcw;
uniform float u_inv_u;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec4 v_col;
out vec3 v_mat;
out float v_zm;

void main() {
    vec3 sp = in_pos * u_scale_xyz;
    vec3 wp = (u_Rwe * sp) * u_u + u_ego_g;
    v_world_pos = wp;
    v_world_norm = normalize(u_Rwe * in_norm);
    v_col = in_col;
    v_mat = in_mat;
    vec3 pc = u_Rcw * wp + u_tcw;
    v_zm = pc.z * u_inv_u;
    gl_Position = u_mvp * vec4(wp, 1.0);
}
"""

CAR_DYN_FRAG = """
#version 330
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec4 v_col;
in vec3 v_mat;
in float v_zm;

uniform vec3 u_cam_pos;
uniform vec3 u_up;
uniform vec3 u_sun_dir;
uniform vec3 u_sky_col;
uniform vec3 u_paint_rgb;
uniform int u_use_tint;
uniform int u_check_occ;
uniform sampler2D u_occ_depth;
uniform ivec2 u_res_i;

out vec4 f_color;

void main() {
    if (u_check_occ == 1) {
        ivec2 pxi = clamp(ivec2(gl_FragCoord.xy), ivec2(0), u_res_i - ivec2(1));
        float occ_z = texelFetch(u_occ_depth, pxi, 0).r;
        if (v_zm > occ_z + 1.15) discard;
    }

    vec3 N = normalize(v_world_norm);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    if (dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(u_sun_dir);
    vec3 H = normalize(L + V);
    vec3 R = reflect(-V, N);

    float rough = clamp(v_mat.x, 0.05, 1.0);
    float coat = clamp(v_mat.y, 0.0, 1.0);
    float emis = v_mat.z;

    bool is_dyn_body = (u_use_tint == 1 && coat > 0.88 && coat < 0.95);
    vec3 base_rgb = is_dyn_body ? u_paint_rgb : v_col.rgb;

    float hemi = dot(N, u_up) * 0.5 + 0.5;
    float ndl = max(dot(N, L), 0.0);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    float refl_up = clamp(dot(R, u_up) * 0.5 + 0.5, 0.0, 1.0);
    float shininess = mix(140.0, 14.0, rough);
    float spec = pow(max(dot(N, H), 0.0), shininess) * mix(0.95, 0.08, rough);

    vec3 col;
    if (is_dyn_body) {
        // Daylight sRGB street illumination so white/silver/colored traffic vehicles read at true body albedo from side angles
        vec3 amb_dyn = mix(vec3(0.54, 0.56, 0.60), max(u_sky_col * 1.22, vec3(0.72)), hemi);
        vec3 diff = base_rgb * (0.76 * amb_dyn + 0.44 * ndl);
        vec3 env_refl = mix(vec3(0.52, 0.55, 0.59), mix(vec3(0.88, 0.92, 0.97), u_sky_col * 1.18, refl_up), smoothstep(0.35, 0.68, refl_up));
        col = mix(diff, env_refl, coat * (0.06 + 0.30 * fres)) + vec3(spec) * (0.28 + 0.52 * coat);
    } else {
        vec3 gnd_bounce = vec3(0.24, 0.25, 0.27);
        vec3 amb = mix(gnd_bounce, u_sky_col * 1.08, hemi);
        vec3 diff = base_rgb * (0.52 * amb + 0.58 * ndl);
        vec3 env_refl = mix(vec3(0.22, 0.24, 0.27), mix(vec3(0.85, 0.90, 0.96), u_sky_col * 1.15, refl_up), smoothstep(0.38, 0.68, refl_up));
        col = mix(diff, env_refl, coat * (0.14 + 0.58 * fres)) + vec3(spec) * (0.35 + 0.65 * coat);
    }
    if (emis > 0.01) {
        col = mix(col, base_rgb * 1.35, emis);
    }
    f_color = vec4(clamp(col, 0.0, 1.0), v_col.a);
}
"""

PED_VERT = """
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

PED_FRAG = """
#version 330
in vec2 v_uv;
in float v_zm;

uniform sampler2D u_tex;
uniform sampler2D u_occ_depth;
uniform ivec2 u_res_i;
uniform vec3 u_fog_col;

out vec4 f_color;

void main() {
    ivec2 pxi = clamp(ivec2(gl_FragCoord.xy), ivec2(0), u_res_i - ivec2(1));
    float occ_z = texelFetch(u_occ_depth, pxi, 0).r;
    if (v_zm > occ_z + 1.15) discard;

    vec4 s = texture(u_tex, v_uv);
    if (s.a < 0.06) discard;
    float fog = clamp((v_zm - 65.0) / 100.0, 0.0, 0.35);
    vec3 col = mix(s.rgb, u_fog_col, fog);
    f_color = vec4(col, s.a);
}
"""

FLAT_OCC_VERT = """
#version 330
in vec3 in_pos;
in vec4 in_col;
uniform mat4 u_mvp;
uniform mat3 u_Rcw;
uniform vec3 u_tcw;
uniform float u_inv_u;
out vec4 v_col;
out float v_zm;
void main() {
    v_col = in_col;
    vec3 pc = u_Rcw * in_pos + u_tcw;
    v_zm = pc.z * u_inv_u;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

FLAT_OCC_FRAG = """
#version 330
in vec4 v_col;
in float v_zm;
uniform sampler2D u_occ_depth;
uniform ivec2 u_res_i;
uniform int u_check_occ;
out vec4 f_color;
void main() {
    if (u_check_occ == 1) {
        ivec2 pxi = clamp(ivec2(gl_FragCoord.xy), ivec2(0), u_res_i - ivec2(1));
        float occ_z = texelFetch(u_occ_depth, pxi, 0).r;
        if (v_zm > occ_z + 1.15) discard;
    }
    f_color = v_col;
}
"""


def load_v5_splats_sh3(ply_path: Path, surf_meta: dict, surf_dir: Path, device: str = "cuda"):
    """
    Load V5 sky-supervised SH3 3DGS while KEEPING all 939-view 3DGS sidewalk splats
    (only deduplicating strict road asphalt <0.22m and opaque vertical facade quads),
    and returning a tall vertical-structure subset (`h_above_road >= 0.68m`) for clean 3D actor occlusion!
    """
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

    is_extreme_needle = (r_max_m > 0.72) & (aniso > 10.0)
    keep = (alpha_np > 0.05) & (r_max_m < 2.2) & (~is_extreme_needle) & (h_above_road > -0.35) & (h_above_road < 30.0)

    s0_a, l0_a, res_a = float(surf_meta["s_min"]), float(surf_meta["l_min"]), float(surf_meta["res_m"])
    aw_a, ah_a = int(surf_meta["width_px"]), int(surf_meta["height_px"])
    ax_i = np.floor((s_m - s0_a) / res_a).astype(np.int32)
    ay_i = np.floor((l_m - l0_a) / res_a).astype(np.int32)
    in_box = (ax_i >= 0) & (ax_i < aw_a) & (ay_i >= 0) & (ay_i < ah_a)

    # Strip low asphalt splats (< 0.22m) ONLY inside opaque core of strict Road Atlas (keep all 3DGS sidewalks!)
    rd_bgra = cv2.imread(str(surf_dir / "road_atlas_rgba.png"), cv2.IMREAD_UNCHANGED)
    if rd_bgra is not None:
        rd_core = np.zeros(len(xyz), dtype=bool)
        rd_core[in_box] = rd_bgra[ay_i[in_box], ax_i[in_box], 3] >= 220
        keep &= ~((h_above_road < 0.22) & rd_core)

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

    tall_sub = (h_above_road[keep] >= 0.68) & (r_max_m[keep] <= 1.35)
    print(
        f"[v5-02] V5 SH3 PLY {len(xyz):,} -> {int(keep.sum()):,} splats (sidewalk 3DGS preserved; "
        f"tall 3D occluders={int(tall_sub.sum()):,})",
        flush=True,
    )

    xyz_t = torch.from_numpy(xyz[keep]).to(device)
    alpha_t = torch.from_numpy(alpha_np[keep]).to(device)
    s_t = torch.from_numpy(np.minimum(s_np[keep], 2.2 * u)).to(device)
    q_t = torch.from_numpy(rots[keep]).to(device)
    q_t = q_t / (q_t.norm(dim=1, keepdim=True) + 1e-8)
    dc_t = torch.from_numpy(f_dc[keep]).to(device)
    rest_t = torch.from_numpy(f_rest[keep]).to(device).reshape(-1, 3, 15).permute(0, 2, 1).contiguous()

    w, x, y, z = q_t[:, 0], q_t[:, 1], q_t[:, 2], q_t[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)
    RS = R * s_t.unsqueeze(1)
    sigma_world = torch.bmm(RS, RS.transpose(1, 2))
    tall_t = torch.from_numpy(tall_sub).to(device)
    return (
        xyz_t, sigma_world, dc_t, rest_t, alpha_t,
        xyz_t[tall_t], sigma_world[tall_t], dc_t[tall_t], rest_t[tall_t], alpha_t[tall_t],
    )


def build_ped_shadow_verts(foot_w: np.ndarray, cam_right: np.ndarray, cam_fwd_h: np.ndarray, n_up: np.ndarray, u: float, rad_m: float = 0.42) -> np.ndarray:
    """Soft elliptical contact shadow on sidewalk/crosswalk beneath each walking pedestrian."""
    ctr = foot_w + (0.02 * u) * n_up
    n_seg = 16
    verts = []
    c_in = (0.04, 0.04, 0.05, 0.38)
    c_out = (0.04, 0.04, 0.05, 0.0)
    for i in range(n_seg):
        a0 = 2.0 * math.pi * i / n_seg
        a1 = 2.0 * math.pi * (i + 1) / n_seg
        p0 = ctr + (math.cos(a0) * rad_m * u) * cam_right + (math.sin(a0) * rad_m * 0.75 * u) * cam_fwd_h
        p1 = ctr + (math.cos(a1) * rad_m * u) * cam_right + (math.sin(a1) * rad_m * 0.75 * u) * cam_fwd_h
        verts.extend([(*ctr.astype(np.float32), *c_in), (*p0.astype(np.float32), *c_out), (*p1.astype(np.float32), *c_out)])
    return np.array(verts, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--fused-sub", type=str, default="sfm_fused_v4")
    ap.add_argument("--surf-sub", type=str, default="surfaces_v4")
    ap.add_argument("--splats-sub", type=str, default="splats_v4")
    ap.add_argument("--actors-sub", type=str, default="actors_4d")
    ap.add_argument("--out-sub", type=str, default="chase_v4")
    ap.add_argument("--glb", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--height", type=int, default=864)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--end-frame", type=int, default=-1)
    args = ap.parse_args()

    fused_dir = args.work_dir / args.fused_sub
    surf_dir = args.work_dir / args.surf_sub
    ply_path = args.work_dir / args.splats_sub / "scene.ply"
    actors_dir = args.work_dir / args.actors_sub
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
    actors_data = {"frames": {}}
    if (actors_dir / "tracks_24fps.json").exists():
        actors_data = json.loads((actors_dir / "tracks_24fps.json").read_text(encoding="utf-8"))
        print(
            f"[v5-02] Loaded 4D tracks: {actors_data.get('total_vehicle_tracks', 0)} moving vehicles, "
            f"{actors_data.get('total_pedestrian_tracks', 0)} walking pedestrians/cyclists!",
            flush=True,
        )

    u = float(traj["unit_per_meter"])
    n_up = np.array(traj["ground_normal"], dtype=np.float64)
    vfov = float(traj["vfov_deg"])
    fps = float(traj["out_fps"])

    W, H = args.width, args.height
    fy = H / (2.0 * math.tan(math.radians(vfov) / 2.0))
    fx = fy
    cx, cy = W / 2.0, H / 2.0
    near, far = 0.25 * u, 260.0 * u

    (
        xyz_obj, sig_obj, dc_obj, rest_obj, a_obj,
        xyz_tall, sig_tall, dc_tall, rest_tall, a_tall,
    ) = load_v5_splats_sh3(ply_path, surf_meta, surf_dir)
    opaque_v, glass_v = load_vehicle_proxy_mesh(args.glb)

    ctx = moderngl.create_standalone_context()
    prog_sky = ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
    prog_surf = ctx.program(vertex_shader=SURF_VERT, fragment_shader=SURF_FRAG)
    prog_cd = ctx.program(vertex_shader=SURF_VERT, fragment_shader=CONF_DEPTH_FRAG)
    prog_splat = ctx.program(vertex_shader=SPLAT_VERT, fragment_shader=SPLAT_FRAG)
    prog_splat_dep = ctx.program(vertex_shader=SPLAT_DEPTH_VERT, fragment_shader=SPLAT_DEPTH_FRAG)
    prog_car = ctx.program(vertex_shader=CAR_DYN_VERT, fragment_shader=CAR_DYN_FRAG)
    prog_ped = ctx.program(vertex_shader=PED_VERT, fragment_shader=PED_FRAG)
    prog_flat = ctx.program(vertex_shader=FLAT_OCC_VERT, fragment_shader=FLAT_OCC_FRAG)

    sky_rgb = np.array(traj.get("mean_sky_rgb", [134.0, 148.0, 186.0]), dtype=np.float32) / 255.0
    sky_hor = np.clip(sky_rgb * 0.62 + np.array([0.36, 0.38, 0.41], dtype=np.float32), 0.0, 1.0)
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
    prog_car["u_inv_u"].value = float(1.0 / u)
    prog_car["u_res_i"].value = (int(W), int(H))
    prog_car["u_occ_depth"].value = 2

    prog_ped["u_inv_u"].value = float(1.0 / u)
    prog_ped["u_res_i"].value = (int(W), int(H))
    prog_ped["u_fog_col"].value = tuple(float(x) for x in sky_hor)
    prog_ped["u_tex"].value = 0
    prog_ped["u_occ_depth"].value = 2

    prog_flat["u_inv_u"].value = float(1.0 / u)
    prog_flat["u_res_i"].value = (int(W), int(H))
    prog_flat["u_occ_depth"].value = 2

    def upload_rgba_tex(png_path: Path):
        bgra = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        th, tw = rgba.shape[:2]
        tex = ctx.texture((tw, th), 4, rgba.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 16.0
        return tex

    def upload_gray_tex(png_path: Path):
        g = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        th, tw = g.shape[:2]
        tex = ctx.texture((tw, th), 1, g.tobytes())
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return tex

    tex_road = upload_rgba_tex(surf_dir / "road_atlas_rgba.png")
    tex_road_conf = upload_gray_tex(surf_dir / "road_conf.png")
    tex_sw = upload_rgba_tex(surf_dir / "sidewalk_atlas_rgba.png")
    tex_sw_conf = upload_gray_tex(surf_dir / "sidewalk_conf.png")

    road_verts = build_curved_ground_mesh(surf_meta, n_strips=260)
    sw_verts, _ = build_raised_sidewalk_and_curb_meshes(surf_meta, n_strips=260)

    vbo_road = ctx.buffer(road_verts.tobytes())
    vao_road = ctx.vertex_array(prog_surf, [(vbo_road, "3f 2f", "in_pos", "in_uv")])
    vao_road_cd = ctx.vertex_array(prog_cd, [(vbo_road, "3f 2f", "in_pos", "in_uv")])

    vbo_sw = ctx.buffer(sw_verts.tobytes())
    vao_sw = ctx.vertex_array(prog_surf, [(vbo_sw, "3f 2f", "in_pos", "in_uv")])
    vao_sw_cd = ctx.vertex_array(prog_cd, [(vbo_sw, "3f 2f", "in_pos", "in_uv")])

    facade_vaos = []
    for fac in surf_meta.get("photographic_facades", []):
        f_path = surf_dir / fac["texture_file"]
        if not f_path.exists():
            continue
        t_fac = upload_rgba_tex(f_path)
        p00, p10, p11, p01 = [tuple(float(x) for x in c) for c in fac["corners_world"]]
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

    vbo_fs = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32).tobytes())
    vao_sky = ctx.vertex_array(prog_sky, [(vbo_fs, "2f", "in_pos")])
    vbo_quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32).tobytes())

    vbo_opaque = ctx.buffer(opaque_v.tobytes())
    vao_opaque = ctx.vertex_array(prog_car, [(vbo_opaque, "3f 3f 4f 3f", "in_pos", "in_norm", "in_col", "in_mat")])
    vao_glass = None
    if len(glass_v) > 0:
        vbo_glass = ctx.buffer(glass_v.tobytes())
        vao_glass = ctx.vertex_array(prog_car, [(vbo_glass, "3f 3f 4f 3f", "in_pos", "in_norm", "in_col", "in_mat")])

    depth_rb = ctx.depth_renderbuffer((W, H))
    fbo_main_tex = ctx.texture((W, H), 4, dtype="f2")
    fbo_main = ctx.framebuffer(color_attachments=[fbo_main_tex], depth_attachment=depth_rb)

    fbo_cd_tex = ctx.texture((W, H), 4, dtype="f4")
    fbo_cd_depth = ctx.depth_renderbuffer((W, H))
    fbo_cd = ctx.framebuffer(color_attachments=[fbo_cd_tex], depth_attachment=fbo_cd_depth)

    fbo_obj_tex = ctx.texture((W, H), 4, dtype="f4")
    fbo_obj = ctx.framebuffer(color_attachments=[fbo_obj_tex], depth_attachment=depth_rb)

    occ_depth_tex = ctx.texture((W, H), 1, dtype="f4")
    occ_depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

    msaa_col = ctx.renderbuffer((W, H), 4, samples=4)
    msaa_dep = ctx.depth_renderbuffer((W, H), samples=4)
    fbo_msaa = ctx.framebuffer(color_attachments=[msaa_col], depth_attachment=msaa_dep)
    res_tex = ctx.texture((W, H), 4)
    fbo_res = ctx.framebuffer(color_attachments=[res_tex])

    sprite_tex_cache: dict[str, moderngl.Texture] = {}

    def get_ped_tex(sp_name: str) -> moderngl.Texture | None:
        if sp_name in sprite_tex_cache:
            return sprite_tex_cache[sp_name]
        p_sp = actors_dir / "sprites" / sp_name
        if not p_sp.exists():
            return None
        bgra = cv2.imread(str(p_sp), cv2.IMREAD_UNCHANGED)
        if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
            return None
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        t_sp = ctx.texture((rgba.shape[1], rgba.shape[0]), 4, rgba.tobytes())
        t_sp.build_mipmaps()
        t_sp.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        sprite_tex_cache[sp_name] = t_sp
        if len(sprite_tex_cache) > 180:
            k_old = next(iter(sprite_tex_cache))
            sprite_tex_cache.pop(k_old).release()
        return t_sp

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
    if args.end_frame > 0:
        frames = [f for f in frames if args.start_frame <= int(f["idx"]) <= args.end_frame]
    path_samples = traj["path_samples"]

    print(f"[v5-02] Rendering {len(frames)} V5 4D HD frames ({W}x{H} @ {fps}fps)...", flush=True)
    for fr in tqdm(frames, desc="V5 4D HD 24fps Render"):
        idx = int(fr["idx"])
        t_now = float(fr["t"])
        R_cw = np.array(fr["R_cw"], dtype=np.float64)
        t_cw = np.array(fr["t_cw"], dtype=np.float64)
        ego_g = np.array(fr["ego_ground"], dtype=np.float64)
        ego_f3 = np.array(fr.get("ego_fwd_3d", fr["ego_fwd"]), dtype=np.float64)
        chase_pos = np.array(fr["chase_pos"], dtype=np.float64)

        mvp = build_colmap_mvp(R_cw, t_cw, fx, fy, cx, cy, W, H, near, far)
        R_wc_cm = R_cw.astype(np.float32)
        R_cw_gl = R_cw.T.astype(np.float32)

        # 1. Surface confidence & metric depth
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

        # Render sidewalk into fbo_cd with `u_base_conf = 0.0` so `surf_depth_m` has curved sidewalk metric depth
        # while `surf_conf = 0.0` lets Difix-ref polish 3DGS sidewalks at 100% strength!
        tex_sw.use(location=0); tex_sw_conf.use(location=1)
        prog_cd["u_base_conf"].value = 0.0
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

        # 2. Static FP16 World Render (Sky -> Opaque Surface Cores -> SH3 3DGS -> Soft Rims)
        fbo_main.use()
        fbo_main.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        prog_sky["u_Rwc"].write(R_wc_cm.tobytes())
        vao_sky.render(moderngl.TRIANGLES)

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        fbo_main.depth_mask = True
        prog_surf["u_mvp"].write(mvp.tobytes())
        prog_surf["u_Rcw"].write(R_cw_gl.tobytes())
        prog_surf["u_tcw"].value = tuple(float(x) for x in t_cw)
        prog_surf["u_tex"].value = 0
        prog_surf["u_pass_mode"].value = 0

        tex_road.use(location=0); vao_road.render(moderngl.TRIANGLES)
        for t_fac, vao_f, _ in facade_vaos:
            t_fac.use(location=0); vao_f.render(moderngl.TRIANGLES)

        inst_obj = eval_sh3_and_project(xyz_obj, sig_obj, dc_obj, rest_obj, a_obj, chase_pos, R_cw, t_cw, fx, fy, cx, cy, W, H, u, near, far)
        render_splat_layer(fbo_main, inst_obj)

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo_main.depth_mask = False
        prog_surf["u_pass_mode"].value = 1
        tex_road.use(location=0); vao_road.render(moderngl.TRIANGLES)
        for t_fac, vao_f, _ in facade_vaos:
            t_fac.use(location=0); vao_f.render(moderngl.TRIANGLES)
        fbo_main.depth_mask = True

        hdr_rgba = np.flipud(np.frombuffer(fbo_main.read(components=4, dtype="f2"), dtype=np.float16).reshape(H, W, 4))
        pre_difix_rgb = np.clip(hdr_rgba[:, :, :3].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)

        obj_depth_m, obj_cov = render_splat_depth_cov(fbo_obj, inst_obj)
        scene_depth_m = np.where((obj_cov > 0.40) & (obj_depth_m > 0.3), obj_depth_m, surf_depth_m)

        unocc_surf = np.clip(1.0 - 1.8 * obj_cov, 0.0, 1.0)
        non_road_surf = np.maximum(0.0, surf_conf - road_conf)
        total_conf = np.clip(road_conf * unocc_surf + 0.72 * non_road_surf * unocc_surf, 0.0, 1.0)
        visible_road_conf = road_conf * np.clip(1.0 - obj_cov * 3.5, 0.0, 1.0)

        conf_u8 = np.clip(total_conf * 255.0 + 0.5, 0, 255).astype(np.uint8)
        road_lock_u8 = np.clip(visible_road_conf * 255.0 + 0.5, 0, 255).astype(np.uint8)

        # Build 3D foreground occluder depth map ONLY from tall vertical 3DGS structures (`h_above_road >= 0.68m`)
        # so ground/sidewalk pavement splats NEVER self-occlude walking pedestrians or dynamic vehicles!
        inst_tall = eval_sh3_and_project(xyz_tall, sig_tall, dc_tall, rest_tall, a_tall, chase_pos, R_cw, t_cw, fx, fy, cx, cy, W, H, u, near, far)
        tall_depth_m, tall_cov = render_splat_depth_cov(fbo_obj, inst_tall)
        occ_m = np.where((tall_cov >= 0.78) & (tall_depth_m > 0.5), tall_depth_m, 1e5).astype(np.float32)
        occ_depth_tex.write(np.flipud(occ_m).tobytes())
        occ_depth_tex.use(location=2)

        # 3. 4x MSAA 4D Dynamic Layer: Ego 3D Vehicle Proxy + Trajectory Ribbon + Moving Traffic Vehicles + Walking Pedestrians!
        f_act = actors_data.get("frames", {}).get(str(idx), {"vehicles": [], "pedestrians": []})
        dyn_vehs = f_act.get("vehicles", [])
        dyn_peds = f_act.get("pedestrians", [])

        fbo_msaa.use()
        fbo_msaa.depth_mask = True
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo_msaa.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        prog_flat["u_mvp"].write(mvp.tobytes())
        prog_flat["u_Rcw"].write(R_cw_gl.tobytes())
        prog_flat["u_tcw"].value = tuple(float(x) for x in t_cw)

        # 3A. Contact shadows & ego trajectory path ribbon
        fbo_msaa.depth_mask = False
        prog_flat["u_check_occ"].value = 0
        for verts in (build_shadow_world_verts(ego_g, ego_f3, n_up, u), build_ribbon_world_verts(path_samples, t_now, n_up, u)):
            if len(verts) > 0:
                vb_t = ctx.buffer(verts.tobytes())
                va_t = ctx.vertex_array(prog_flat, [(vb_t, "3f 4f", "in_pos", "in_col")])
                va_t.render(moderngl.TRIANGLES)
                va_t.release(); vb_t.release()

        # Dynamic vehicle & pedestrian contact shadows (depth-occluded by foreground trees!)
        prog_flat["u_check_occ"].value = 1
        cam_right_w = R_cw[0]
        cam_right_h = cam_right_w - float(np.dot(cam_right_w, n_up)) * n_up
        cam_right_h /= np.linalg.norm(cam_right_h) + 1e-9
        cam_fwd_h = np.cross(n_up, cam_right_h); cam_fwd_h /= np.linalg.norm(cam_fwd_h) + 1e-9

        dyn_shad_chunks = []
        for dv in dyn_vehs:
            dv_p = np.array(dv["pos_world"], dtype=np.float64)
            dv_f = np.array(dv["fwd_3d"], dtype=np.float64)
            dyn_shad_chunks.append(build_shadow_world_verts(dv_p, dv_f, n_up, u))
        for dp in dyn_peds:
            dp_f = np.array(dp["foot_world"], dtype=np.float64)
            dyn_shad_chunks.append(build_ped_shadow_verts(dp_f, cam_right_h, cam_fwd_h, n_up, u))
        if dyn_shad_chunks:
            all_sh = np.vstack(dyn_shad_chunks).astype(np.float32)
            vb_s = ctx.buffer(all_sh.tobytes())
            va_s = ctx.vertex_array(prog_flat, [(vb_s, "3f 4f", "in_pos", "in_col")])
            va_s.render(moderngl.TRIANGLES)
            va_s.release(); vb_s.release()

        # 3B. Opaque 3D Vehicle Meshes (Ego ego vehicle + All 4D Moving Traffic Vehicles!)
        fbo_msaa.depth_mask = True
        prog_car["u_mvp"].write(mvp.tobytes())
        prog_car["u_Rcw"].write(R_cw_gl.tobytes())
        prog_car["u_tcw"].value = tuple(float(x) for x in t_cw)
        prog_car["u_cam_pos"].value = tuple(float(x) for x in chase_pos)

        def draw_car_instance(pos_w, fwd_3, scale_xyz, paint_rgb, use_tint: int, check_occ: int, pass_glass: bool):
            lft = np.cross(n_up, fwd_3); lft /= np.linalg.norm(lft) + 1e-9
            up_l = np.cross(fwd_3, lft); up_l /= np.linalg.norm(up_l) + 1e-9
            R_we = np.column_stack([fwd_3, lft, up_l]).astype(np.float32)
            prog_car["u_Rwe"].write(R_we.T.tobytes())
            prog_car["u_ego_g"].value = tuple(float(x) for x in pos_w)
            prog_car["u_scale_xyz"].value = tuple(float(x) for x in scale_xyz)
            prog_car["u_paint_rgb"].value = tuple(float(x) for x in paint_rgb)
            prog_car["u_use_tint"].value = int(use_tint)
            prog_car["u_check_occ"].value = int(check_occ)
            if not pass_glass:
                vao_opaque.render(moderngl.TRIANGLES)
            elif vao_glass is not None:
                vao_glass.render(moderngl.TRIANGLES)

        # Ego ego vehicle (opaque)
        draw_car_instance(ego_g, ego_f3, (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), use_tint=0, check_occ=0, pass_glass=False)
        # 4D Moving Traffic Vehicles (opaque)
        for dv in dyn_vehs:
            draw_car_instance(
                np.array(dv["pos_world"], dtype=np.float64),
                np.array(dv["fwd_3d"], dtype=np.float64),
                dv.get("scale_xyz", [1.0, 1.0, 1.0]),
                dv.get("paint_rgb", [0.75, 0.77, 0.80]),
                use_tint=1, check_occ=1, pass_glass=False,
            )

        # Glass pass for Ego + 4D Moving Vehicles
        fbo_msaa.depth_mask = False
        draw_car_instance(ego_g, ego_f3, (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), use_tint=0, check_occ=0, pass_glass=True)
        for dv in dyn_vehs:
            draw_car_instance(
                np.array(dv["pos_world"], dtype=np.float64),
                np.array(dv["fwd_3d"], dtype=np.float64),
                dv.get("scale_xyz", [1.0, 1.0, 1.0]),
                dv.get("paint_rgb", [0.75, 0.77, 0.80]),
                use_tint=1, check_occ=1, pass_glass=True,
            )

        # 3C. 4D Walking Pedestrians & Cyclists (sorted back-to-front, depth-tested against cars & occluded by 3DGS trees!)
        if dyn_peds:
            prog_ped["u_mvp"].write(mvp.tobytes())
            prog_ped["u_Rcw"].write(R_cw_gl.tobytes())
            prog_ped["u_tcw"].value = tuple(float(x) for x in t_cw)
            ped_sorted = sorted(
                dyn_peds,
                key=lambda d: float(np.linalg.norm(np.array(d["foot_world"], dtype=np.float64) - chase_pos)),
                reverse=True,
            )
            for dp in ped_sorted:
                t_sp = get_ped_tex(dp["sprite"])
                if t_sp is None:
                    continue
                foot = np.array(dp["foot_world"], dtype=np.float64)
                hm = float(dp["height_m"]) * u
                hw = 0.5 * float(dp["width_m"]) * u
                bL = (foot - hw * cam_right_h).astype(np.float32)
                bR = (foot + hw * cam_right_h).astype(np.float32)
                tR = (bR + hm * n_up).astype(np.float32)
                tL = (bL + hm * n_up).astype(np.float32)
                qv_p = np.array([
                    (*bL, 0.0, 1.0), (*bR, 1.0, 1.0), (*tR, 1.0, 0.0),
                    (*bL, 0.0, 1.0), (*tR, 1.0, 0.0), (*tL, 0.0, 0.0),
                ], dtype=np.float32).ravel()
                t_sp.use(location=0)
                vb_p = ctx.buffer(qv_p.tobytes())
                va_p = ctx.vertex_array(prog_ped, [(vb_p, "3f 2f", "in_pos", "in_uv")])
                va_p.render(moderngl.TRIANGLES)
                va_p.release(); vb_p.release()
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
        np.save(str(dirs["depth"] / f"chase_{idx:04d}.npy"), scene_depth_m.astype(np.float16))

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
            for xi, lbl in [(10, "V5 4D Pre-Difix HD"), (522, "3DGS Opacity"), (1034, "Obs Confidence"), (1546, "Fused Metric Depth")]:
                cv2.putText(row, lbl, (xi, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(dirs["diag"] / f"diag_compositor_{idx:04d}.jpg"), row)

    mp4_nodif = out_root / "dashcam_4d_v4_nodifix.mp4"
    start_num = int(frames[0]["idx"]) if frames else 0
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(int(round(fps))),
        "-start_number", str(start_num),
        "-i", str(dirs["nodifix"] / "chase_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
        str(mp4_nodif),
    ], check=True)
    print(f"[v5-02] V5 4D HD 24fps render complete -> {mp4_nodif}", flush=True)


if __name__ == "__main__":
    main()
