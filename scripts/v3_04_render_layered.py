#!/usr/bin/env python3
"""
V3 Step 4: Curved-Road Multi-Camera Layered Dashcam 4D Layers Renderer (RTX 5070 ModernGL).

Upgrades over V2:
  1. Renders the 240-strip Piecewise Curved Ground Mesh (`z_road(s)`) textured with the
     wide 37m 4-Camera Seam-Leveled Ground Atlas (`16x` anisotropic mipmapping + exact depth write).
  2. Filters 4-camera 3DGS splats relative to local curved road height `h_above_road = z - z_road(s)`,
     suppresses unconstrained needle-anisotropy floaters, and preserves roadside static parked cars,
     buildings, and trees!
  3. Built-in 4x MSAA real 198,906-triangle 3D Vehicle Proxy (`custom_vehicle.glb`)
     pitch-aligned to local road slope `ego_fwd_3d` + curved-road contact shadow + smooth blue trajectory ribbon!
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
import trimesh
from plyfile import PlyData
from tqdm import tqdm

SH_C0 = 0.28209479177387814

SKY_VERT = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

SKY_FRAG = """
#version 330
in vec2 v_uv;
out vec4 f_color;

uniform vec2 u_res;
uniform vec4 u_intr;
uniform mat3 u_Rwc;
uniform vec3 u_up;
uniform vec3 u_sky_top;
uniform vec3 u_sky_hor;
uniform vec3 u_gnd_hor;

void main() {
    float px = v_uv.x * u_res.x;
    float py = (1.0 - v_uv.y) * u_res.y;
    vec3 ray_c = normalize(vec3((px - u_intr.z) / u_intr.x, (py - u_intr.w) / u_intr.y, 1.0));
    vec3 ray_w = normalize(u_Rwc * ray_c);
    float el = dot(ray_w, u_up);
    vec3 col;
    if (el >= 0.0) {
        float t = pow(clamp(el * 2.6, 0.0, 1.0), 0.65);
        col = mix(u_sky_hor, u_sky_top, t);
    } else {
        float t = clamp(-el * 8.0, 0.0, 1.0);
        col = mix(u_sky_hor, u_gnd_hor, t);
    }
    f_color = vec4(col, 1.0);
}
"""

MESH_VERT = """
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

ATLAS_FRAG = """
#version 330
in vec2 v_uv;
in float v_zm;
uniform sampler2D u_tex;
uniform vec3 u_fog_col;
out vec4 f_color;

void main() {
    vec4 s = texture(u_tex, v_uv);
    if (s.a < 0.02) discard;
    float fog = clamp((v_zm - 65.0) / 90.0, 0.0, 0.60);
    vec3 col = mix(s.rgb, u_fog_col, fog);
    f_color = vec4(col, s.a);
}
"""

ROAD_MASK_DEPTH_FRAG = """
#version 330
in vec2 v_uv;
in float v_zm;
uniform sampler2D u_tex;
uniform sampler2D u_road_mask;
out vec4 f_color;

void main() {
    vec4 s = texture(u_tex, v_uv);
    if (s.a < 0.5) discard;
    float is_road = texture(u_road_mask, v_uv).r;
    f_color = vec4(is_road, max(0.0, v_zm), 1.0, 1.0);
}
"""

SPLAT_VERT = """
#version 330
in vec2 in_quad;
in vec2 in_center;
in vec2 in_axis1;
in vec2 in_axis2;
in vec4 in_color;
in float in_ndc_z;

uniform vec2 u_res;
out vec2 v_local;
out vec4 v_color;

void main() {
    vec2 px = in_center + in_quad.x * in_axis1 + in_quad.y * in_axis2;
    vec2 ndc = vec2((px.x / u_res.x) * 2.0 - 1.0, 1.0 - (px.y / u_res.y) * 2.0);
    gl_Position = vec4(ndc, in_ndc_z, 1.0);
    v_local = in_quad * 3.0;
    v_color = in_color;
}
"""

SPLAT_FRAG = """
#version 330
in vec2 v_local;
in vec4 v_color;
out vec4 f_color;

void main() {
    float r2 = dot(v_local, v_local);
    if (r2 > 9.0) discard;
    float alpha = min(0.99, v_color.a * exp(-0.5 * r2));
    if (alpha < 0.005) discard;
    f_color = vec4(v_color.rgb, alpha);
}
"""

SPLAT_DEPTH_VERT = """
#version 330
in vec2 in_quad;
in vec2 in_center;
in vec2 in_axis1;
in vec2 in_axis2;
in vec4 in_color;
in float in_ndc_z;
in float in_zm;

uniform vec2 u_res;
out vec2 v_local;
out float v_alpha;
out float v_zm;

void main() {
    vec2 px = in_center + in_quad.x * in_axis1 + in_quad.y * in_axis2;
    vec2 ndc = vec2((px.x / u_res.x) * 2.0 - 1.0, 1.0 - (px.y / u_res.y) * 2.0);
    gl_Position = vec4(ndc, in_ndc_z, 1.0);
    v_local = in_quad * 3.0;
    v_alpha = in_color.a;
    v_zm = in_zm;
}
"""

SPLAT_DEPTH_FRAG = """
#version 330
in vec2 v_local;
in float v_alpha;
in float v_zm;
out vec4 f_color;

void main() {
    float r2 = dot(v_local, v_local);
    if (r2 > 9.0) discard;
    float alpha = min(0.99, v_alpha * exp(-0.5 * r2));
    if (alpha < 0.01) discard;
    f_color = vec4(v_zm, 0.0, 0.0, alpha);
}
"""

CAR_VERT = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec4 in_col;
in vec3 in_mat;

uniform mat4 u_mvp;
uniform mat3 u_Rwe;
uniform vec3 u_ego_g;
uniform float u_u;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec4 v_col;
out vec3 v_mat;

void main() {
    vec3 wp = (u_Rwe * in_pos) * u_u + u_ego_g;
    v_world_pos = wp;
    v_world_norm = normalize(u_Rwe * in_norm);
    v_col = in_col;
    v_mat = in_mat;
    gl_Position = u_mvp * vec4(wp, 1.0);
}
"""

CAR_FRAG = """
#version 330
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec4 v_col;
in vec3 v_mat;

uniform vec3 u_cam_pos;
uniform vec3 u_up;
uniform vec3 u_sun_dir;
uniform vec3 u_sky_col;

out vec4 f_color;

void main() {
    vec3 N = normalize(v_world_norm);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    if (dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(u_sun_dir);
    vec3 H = normalize(L + V);
    vec3 R = reflect(-V, N);

    float rough = clamp(v_mat.x, 0.05, 1.0);
    float coat = clamp(v_mat.y, 0.0, 1.0);
    float emis = v_mat.z;

    float hemi = dot(N, u_up) * 0.5 + 0.5;
    vec3 gnd_bounce = vec3(0.24, 0.25, 0.27);
    vec3 amb = mix(gnd_bounce, u_sky_col * 1.08, hemi);

    float ndl = max(dot(N, L), 0.0);
    vec3 diff = v_col.rgb * (0.52 * amb + 0.58 * ndl);

    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    float refl_up = clamp(dot(R, u_up) * 0.5 + 0.5, 0.0, 1.0);
    vec3 env_refl = mix(vec3(0.22, 0.24, 0.27), mix(vec3(0.85, 0.90, 0.96), u_sky_col * 1.15, refl_up), smoothstep(0.38, 0.68, refl_up));

    float shininess = mix(140.0, 14.0, rough);
    float spec = pow(max(dot(N, H), 0.0), shininess) * mix(0.95, 0.08, rough);

    vec3 col = mix(diff, env_refl, coat * (0.14 + 0.58 * fres)) + vec3(spec) * (0.35 + 0.65 * coat);
    if (emis > 0.01) {
        col = mix(col, v_col.rgb * 1.35, emis);
    }
    f_color = vec4(clamp(col, 0.0, 1.0), v_col.a);
}
"""

FLAT_VERT = """
#version 330
in vec3 in_pos;
in vec4 in_col;
uniform mat4 u_mvp;
out vec4 v_col;
void main() {
    v_col = in_col;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

FLAT_FRAG = """
#version 330
in vec4 v_col;
out vec4 f_color;
void main() {
    f_color = v_col;
}
"""


def build_colmap_mvp(R_cw, t_cw, fx, fy, cx, cy, w, h, near, far):
    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = R_cw
    V[:3, 3] = t_cw
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * fx / w
    P[0, 2] = 2.0 * cx / w - 1.0
    P[1, 1] = -2.0 * fy / h
    P[1, 2] = 1.0 - 2.0 * cy / h
    P[2, 2] = (far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = 1.0
    return (P @ V).T.astype(np.float32)


def build_procedural_vehicle_proxy(paint_rgb=(0.82, 0.85, 0.89)):
    """Synthesize a clean, brand-free procedural 3D crossover vehicle proxy (zero external GLB required).
    Ego frame: +X forward, +Y left, +Z up, Z=0 at road tire contact.
    """
    opaque_chunks, glass_chunks = [], []

    def add_mesh(mesh, rgb, rough=0.35, coat=0.5, emis=0.0, alpha=1.0, is_glass=False):
        faces = mesh.faces.reshape(-1)
        pos_f = mesh.vertices[faces].astype(np.float32)
        nrm_f = mesh.vertex_normals[faces].astype(np.float32)
        n_v = len(pos_f)
        col_f = np.tile(np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32), (n_v, 1))
        mat_f = np.tile(np.array([rough, coat, emis], dtype=np.float32), (n_v, 1))
        chk = np.hstack([pos_f, nrm_f, col_f, mat_f])
        (glass_chunks if is_glass else opaque_chunks).append(chk)

    # Lower painted chassis & upper sculpted cabin
    body = trimesh.creation.box(extents=[4.58, 1.88, 0.62])
    body.apply_translation([0.0, 0.0, 0.56])
    add_mesh(body, paint_rgb, rough=0.15, coat=0.90)

    sill = trimesh.creation.box(extents=[4.64, 1.92, 0.14])
    sill.apply_translation([0.0, 0.0, 0.24])
    add_mesh(sill, (0.10, 0.11, 0.13), rough=0.55, coat=0.20)

    cabin = trimesh.creation.box(extents=[2.45, 1.62, 0.52])
    cabin.apply_translation([-0.18, 0.0, 1.11])
    add_mesh(cabin, paint_rgb, rough=0.15, coat=0.90)

    glass = trimesh.creation.box(extents=[2.52, 1.66, 0.44])
    glass.apply_translation([-0.18, 0.0, 1.12])
    add_mesh(glass, (0.06, 0.08, 0.12), rough=0.07, coat=0.98, alpha=0.92, is_glass=True)

    # Rear light bar & front headlights
    tail = trimesh.creation.box(extents=[0.06, 1.64, 0.09])
    tail.apply_translation([-2.30, 0.0, 0.78])
    add_mesh(tail, (0.96, 0.12, 0.10), rough=0.16, coat=0.65, emis=0.88)

    head = trimesh.creation.box(extents=[0.08, 1.56, 0.08])
    head.apply_translation([2.28, 0.0, 0.68])
    add_mesh(head, (0.96, 0.98, 1.0), rough=0.15, coat=0.65, emis=0.80)

    # 4 tires & alloy hubs
    for wx in (-1.42, 1.44):
        for wy in (-0.88, 0.88):
            tire = trimesh.creation.cylinder(radius=0.34, height=0.24, sections=24)
            tire.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
            tire.apply_translation([wx, wy, 0.34])
            add_mesh(tire, (0.08, 0.08, 0.09), rough=0.85, coat=0.05)

    opaque = np.vstack(opaque_chunks).astype(np.float32)
    glass_arr = np.vstack(glass_chunks).astype(np.float32)
    print(f"[vehicle-proxy] Built procedural brand-free 3D vehicle proxy: {len(opaque)//3:,} opaque tris + {len(glass_arr)//3:,} glass tris", flush=True)
    return opaque, glass_arr


def load_vehicle_proxy_mesh(glb_path: Path | None = None, paint_rgb=(0.82, 0.85, 0.89)):
    if glb_path is None or (not Path(glb_path).exists()):
        return build_procedural_vehicle_proxy(paint_rgb=paint_rgb)
    scene = trimesh.load(str(glb_path))
    y_min = float(scene.bounds[0][1])
    M_rot = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    opaque_chunks = []
    glass_chunks = []
    for node_name in scene.graph.nodes_geometry:
        T, geom_name = scene.graph[node_name]
        g = scene.geometry[geom_name]
        if len(g.faces) == 0:
            continue
        v_scene = trimesh.transformations.transform_points(g.vertices, T)
        v_ego = ((v_scene - np.array([0.0, y_min, 0.0])) @ M_rot.T) * 0.01
        n_ego = (g.vertex_normals @ T[:3, :3].T) @ M_rot.T
        n_ego /= np.linalg.norm(n_ego, axis=1, keepdims=True) + 1e-9

        mat = getattr(g.visual, "material", None)
        mname = str(getattr(mat, "name", "") or "").lower()
        gname = str(geom_name).lower()
        bc = getattr(mat, "baseColorFactor", None)

        rough, coat, emis = 0.45, 0.25, 0.0
        alpha = 1.0
        is_glass = False
        if mname == "paint":
            rgb = paint_rgb
            rough, coat = 0.14, 0.92
        elif "back_red_light" in mname or "light_bar_rear" in gname:
            rgb = (1.0, 0.12, 0.10)
            rough, coat, emis = 0.15, 0.6, 0.92
        elif "red_plastic" in mname:
            rgb = (0.85, 0.08, 0.08)
            rough, coat, emis = 0.18, 0.7, 0.35
        elif ("front_white_light" in mname or "headlight" in gname) and "glass" not in mname:
            rgb = (0.98, 0.99, 1.0)
            rough, coat, emis = 0.15, 0.6, 0.85
        elif "glass" in mname or mname == "material_2125773440":
            rgb = (0.06, 0.08, 0.12)
            rough, coat = 0.07, 0.98
            alpha = 0.92
            is_glass = True
        elif "rubber" in mname:
            rgb = (0.08, 0.08, 0.09)
            rough, coat = 0.85, 0.05
        elif "mirror" in mname:
            rgb = (0.78, 0.82, 0.86)
            rough, coat = 0.08, 0.98
        elif "black" in mname:
            rgb = (0.09, 0.10, 0.12)
            rough, coat = 0.35, 0.45
        elif "iron" in mname or "2125780326" in mname:
            rgb = (0.38, 0.40, 0.44)
            rough, coat = 0.30, 0.65
        else:
            if bc is not None and len(bc) >= 3:
                arr = np.array(bc[:3], dtype=np.float32)
                if arr.max() > 1.0:
                    arr /= 255.0
                rgb = tuple(float(x) for x in arr)
            else:
                rgb = (0.25, 0.27, 0.30)

        faces = g.faces.reshape(-1)
        pos_f = v_ego[faces].astype(np.float32)
        nrm_f = n_ego[faces].astype(np.float32)
        n_v = len(pos_f)
        col_f = np.tile(np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32), (n_v, 1))
        mat_f = np.tile(np.array([rough, coat, emis], dtype=np.float32), (n_v, 1))
        chunk = np.hstack([pos_f, nrm_f, col_f, mat_f])
        if is_glass:
            glass_chunks.append(chunk)
        else:
            opaque_chunks.append(chunk)

    opaque = np.vstack(opaque_chunks).astype(np.float32)
    glass = np.vstack(glass_chunks).astype(np.float32) if glass_chunks else np.zeros((0, 13), dtype=np.float32)
    print(f"[vehicle-proxy] Loaded custom GLB vehicle mesh: {len(opaque)//3:,} opaque tris + {len(glass)//3:,} glass tris", flush=True)
    return opaque, glass


def build_curved_ground_mesh(atlas_meta: dict, n_strips: int = 240) -> np.ndarray:
    """Build piecewise curved ground ribbon mesh following `z_road(s)`."""
    origin = np.array(atlas_meta["origin"], dtype=np.float64)
    ex = np.array(atlas_meta["ex"], dtype=np.float64)
    ey = np.array(atlas_meta["ey"], dtype=np.float64)
    n_up = np.array(atlas_meta["n_up"], dtype=np.float64)
    u = float(atlas_meta["unit_per_meter"])
    s0, s1 = float(atlas_meta["s_min"]), float(atlas_meta["s_max"])
    l0, l1 = float(atlas_meta["l_min"]), float(atlas_meta["l_max"])
    prof_s = np.array(atlas_meta["road_profile_s"], dtype=np.float64)
    prof_z = np.array(atlas_meta["road_profile_z"], dtype=np.float64)

    ss = np.linspace(s0, s1, n_strips + 1)
    zz = np.interp(ss, prof_s, prof_z)
    us = (ss - s0) / max(s1 - s0, 1e-6)

    verts = []
    for i in range(n_strips):
        sa, sb = ss[i], ss[i + 1]
        za, zb = zz[i], zz[i + 1]
        ua, ub = us[i], us[i + 1]

        pa0 = (origin + (sa * u) * ex + (l0 * u) * ey + (za * u) * n_up).astype(np.float32)
        pb0 = (origin + (sb * u) * ex + (l0 * u) * ey + (zb * u) * n_up).astype(np.float32)
        pb1 = (origin + (sb * u) * ex + (l1 * u) * ey + (zb * u) * n_up).astype(np.float32)
        pa1 = (origin + (sa * u) * ex + (l1 * u) * ey + (za * u) * n_up).astype(np.float32)

        verts.extend([
            (*pa0, ua, 0.0), (*pb0, ub, 0.0), (*pb1, ub, 1.0),
            (*pa0, ua, 0.0), (*pb1, ub, 1.0), (*pa1, ua, 1.0),
        ])
    return np.array(verts, dtype=np.float32).ravel()


def build_shadow_world_verts(ego_g, ego_f3, n_up, u):
    left = np.cross(n_up, ego_f3)
    left /= np.linalg.norm(left) + 1e-9
    up_loc = np.cross(ego_f3, left)
    up_loc /= np.linalg.norm(up_loc) + 1e-9
    R_we = np.column_stack([ego_f3, left, up_loc])

    verts = []
    segs = 36
    rx_in, ry_in = 2.25, 0.95
    rx_out, ry_out = 3.05, 1.50
    z = 0.016
    for i in range(segs):
        a0 = 2.0 * math.pi * i / segs
        a1 = 2.0 * math.pi * (i + 1) / segs
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        for x, y, zv, al in [(0, 0, z, 0.68), (rx_in * c0, ry_in * s0, z, 0.52), (rx_in * c1, ry_in * s1, z, 0.52)]:
            wp = (R_we @ np.array([x, y, zv])) * u + ego_g
            verts.append((*wp, 0.01, 0.015, 0.025, al))
        for x, y, zv, al in [
            (rx_in * c0, ry_in * s0, z, 0.52), (rx_out * c0, ry_out * s0, z, 0.0), (rx_out * c1, ry_out * s1, z, 0.0),
            (rx_in * c0, ry_in * s0, z, 0.52), (rx_out * c1, ry_out * s1, z, 0.0), (rx_in * c1, ry_in * s1, z, 0.52),
        ]:
            wp = (R_we @ np.array([x, y, zv])) * u + ego_g
            verts.append((*wp, 0.01, 0.015, 0.025, al))
    return np.array(verts, dtype=np.float32)


def build_ribbon_world_verts(path_samples, t_now, n_up, u, width_m=1.45, ahead_m=38.0):
    p_times = np.array([s["t"] for s in path_samples], dtype=np.float64)
    p_pos = np.array([s["pos"] for s in path_samples], dtype=np.float64)
    p_fwd = np.array([s["fwd"] for s in path_samples], dtype=np.float64)
    idx0 = int(np.searchsorted(p_times, t_now))
    pts = []
    dist_acc = 0.0
    prev = None
    for i in range(max(0, idx0), len(path_samples)):
        p, f = p_pos[i], p_fwd[i]
        if prev is not None:
            dist_acc += float(np.linalg.norm(p - prev) / u)
        if dist_acc >= 2.3:
            pts.append((dist_acc - 2.3, p, f))
        prev = p
        if dist_acc > ahead_m + 2.3:
            break
    if len(pts) < 2:
        return np.zeros((0, 7), dtype=np.float32)

    max_d = max(1.0, min(ahead_m, pts[-1][0]))
    half_w = 0.5 * width_m * u
    z_off = 0.035 * u * n_up
    verts = []
    for i in range(len(pts) - 1):
        d0, p0, f0 = pts[i]
        d1, p1, f1 = pts[i + 1]
        l0 = np.cross(n_up, f0); l0 /= np.linalg.norm(l0) + 1e-9
        l1 = np.cross(n_up, f1); l1 /= np.linalg.norm(l1) + 1e-9
        t0 = float(np.clip(d0 / max_d, 0.0, 1.0))
        t1 = float(np.clip(d1 / max_d, 0.0, 1.0))
        a0 = float(0.76 * ((1.0 - t0) ** 1.45))
        a1 = float(0.76 * ((1.0 - t1) ** 1.45))
        c0 = (0.14 + 0.14 * t0, 0.48 + 0.18 * t0, 0.99, a0)
        c1 = (0.14 + 0.14 * t1, 0.48 + 0.18 * t1, 0.99, a1)
        v0L, v0R = p0 + l0 * half_w + z_off, p0 - l0 * half_w + z_off
        v1L, v1R = p1 + l1 * half_w + z_off, p1 - l1 * half_w + z_off
        verts.extend([(*v0L, *c0), (*v0R, *c0), (*v1R, *c1), (*v0L, *c0), (*v1R, *c1), (*v1L, *c1)])
    return np.array(verts, dtype=np.float32)


def load_cleaned_ply(ply_path: Path, atlas_meta: dict, atlas_dir: Path | None = None, drop_road_splats: bool = True, device: str = "cuda"):
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    opac = np.asarray(v["opacity"], dtype=np.float32)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    rots = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)

    u = float(atlas_meta["unit_per_meter"])
    origin = np.array(atlas_meta["origin"], dtype=np.float32)
    ex = np.array(atlas_meta["ex"], dtype=np.float32)
    ey = np.array(atlas_meta["ey"], dtype=np.float32)
    n_up = np.array(atlas_meta["n_up"], dtype=np.float32)
    prof_s = np.array(atlas_meta["road_profile_s"], dtype=np.float64)
    prof_z = np.array(atlas_meta["road_profile_z"], dtype=np.float64)

    alpha_np = 1.0 / (1.0 + np.exp(-np.clip(opac, -20, 20)))
    s_np = np.exp(np.clip(scales, -15, 5))
    s_sorted = np.sort(s_np, axis=1)
    r_max_m = s_sorted[:, 2] / u
    aniso = s_sorted[:, 2] / np.maximum(s_sorted[:, 1], 1e-7)

    rel = (xyz - origin) / u
    s_m = rel @ ex
    l_signed_m = rel @ ey
    lat_m = np.abs(l_signed_m)
    z_road_local = np.interp(s_m.astype(np.float64), prof_s, prof_z).astype(np.float32)
    h_above_road_m = (rel @ n_up) - z_road_local

    # Remove extreme giant floaters & stretched radial needle splats while keeping trees, buildings, poles, and parked cars!
    is_giant_needle = (r_max_m > 0.90) & (aniso > 12.0)
    keep = (alpha_np > 0.045) & (r_max_m < 2.6) & (~is_giant_needle) & (h_above_road_m > -0.35) & (h_above_road_m < 30.0)
    if drop_road_splats:
        # Only strip flat asphalt-level splats (< 0.26m above curved road) WHERE the Ground Atlas actually has solid opaque coverage!
        # Outside the Ground Atlas border (or under its feathered rim), keep 4-camera 3DGS ground/curb splats so zero grey gap appears!
        atlas_covered = lat_m < 14.5
        if atlas_dir is not None and (atlas_dir / "atlas_rgba.png").exists():
            a_bgra = cv2.imread(str(atlas_dir / "atlas_rgba.png"), cv2.IMREAD_UNCHANGED)
            if a_bgra is not None and a_bgra.ndim == 3 and a_bgra.shape[2] == 4:
                ah_a, aw_a = a_bgra.shape[:2]
                obs_b = (a_bgra[:, :, 3] > 127).astype(np.uint8)
                dist_b = cv2.distanceTransform(obs_b, cv2.DIST_L2, 5)
                s0_a = float(atlas_meta["s_min"])
                l0_a = float(atlas_meta["l_min"])
                res_a = float(atlas_meta["res_m"])
                ax_i = np.floor((s_m - s0_a) / res_a).astype(np.int32)
                ay_i = np.floor((l_signed_m - l0_a) / res_a).astype(np.int32)
                in_box = (ax_i >= 0) & (ax_i < aw_a) & (ay_i >= 0) & (ay_i < ah_a)
                atlas_covered = np.zeros(len(xyz), dtype=bool)
                if np.any(in_box):
                    # Solid opaque interior of Ground Atlas (>= 33px = 0.99m inside observed boundary, matching soft_a=(dist_in-1)/32 reaching 1.0 at 33 texels!)
                    atlas_covered[in_box] = dist_b[ay_i[in_box], ax_i[in_box]] >= 33.0
        in_flat_pavement = (h_above_road_m < 0.26) & atlas_covered
        keep &= (~in_flat_pavement)

    print(f"[v3-04] PLY {len(xyz):,} -> {int(keep.sum()):,} cleaned 4-camera object splats (drop_road={drop_road_splats})", flush=True)

    xyz_t = torch.from_numpy(xyz[keep]).to(device)
    alpha_t = torch.from_numpy(alpha_np[keep]).to(device)
    s_t = torch.from_numpy(np.minimum(s_np[keep], 2.6 * u)).to(device)
    q_t = torch.from_numpy(rots[keep]).to(device)
    q_t = q_t / (q_t.norm(dim=1, keepdim=True) + 1e-8)
    rgb_t = (0.5 + SH_C0 * torch.from_numpy(f_dc[keep]).to(device)).clamp(0.0, 1.0)

    w, x, y, z = q_t[:, 0], q_t[:, 1], q_t[:, 2], q_t[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)

    RS = R * s_t.unsqueeze(1)
    sigma_world = torch.bmm(RS, RS.transpose(1, 2))
    return xyz_t, sigma_world, rgb_t, alpha_t


@torch.no_grad()
def project_splats_with_depth(xyz, sigma_world, rgb, alpha, R_cw, t_cw, fx, fy, cx, cy, width, height, u, near, far):
    R = torch.tensor(R_cw, dtype=torch.float32, device=xyz.device)
    t = torch.tensor(t_cw, dtype=torch.float32, device=xyz.device)

    p_cam = xyz @ R.T + t
    tz = p_cam[:, 2]
    tz_m = tz / u

    valid = (tz > near) & (tz < far) & (tz_m > 5.0)
    if not valid.any():
        return np.zeros((0, 12), dtype=np.float32)

    p_cam = p_cam[valid]
    sig = sigma_world[valid]
    c_rgb = rgb[valid]
    tz = p_cam[:, 2]
    tz_m = tz / u
    fade = ((tz_m - 5.0) / 3.2).clamp(0.0, 1.0)
    c_a = alpha[valid] * fade

    tx, ty = p_cam[:, 0], p_cam[:, 1]
    u_px = fx * (tx / tz) + cx
    v_px = fy * (ty / tz) + cy

    margin = 180.0
    in_view = (u_px > -margin) & (u_px < width + margin) & (v_px > -margin) & (v_px < height + margin) & (c_a > 0.01)
    if not in_view.any():
        return np.zeros((0, 12), dtype=np.float32)

    p_cam = p_cam[in_view]
    sig = sig[in_view]
    c_rgb = c_rgb[in_view]
    c_a = c_a[in_view]
    u_px = u_px[in_view]
    v_px = v_px[in_view]
    tx, ty, tz = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]

    order = torch.argsort(tz, descending=True)
    sig = sig[order]
    c_rgb = c_rgb[order]
    c_a = c_a[order]
    u_px = u_px[order]
    v_px = v_px[order]
    tx, ty, tz = tx[order], ty[order], tz[order]

    M = torch.matmul(R.unsqueeze(0), sig)
    sig_cam = torch.matmul(M, R.T.unsqueeze(0))

    lim_x = 1.3 * (width / (2.0 * fx))
    lim_y = 1.3 * (height / (2.0 * fy))
    tx_c = (tx / tz).clamp(-lim_x, lim_x) * tz
    ty_c = (ty / tz).clamp(-lim_y, lim_y) * tz

    inv_z = 1.0 / tz
    inv_z2 = inv_z * inv_z
    j00 = fx * inv_z
    j02 = -fx * tx_c * inv_z2
    j11 = fy * inv_z
    j12 = -fy * ty_c * inv_z2

    s00, s01, s02 = sig_cam[:, 0, 0], sig_cam[:, 0, 1], sig_cam[:, 0, 2]
    s11, s12, s22 = sig_cam[:, 1, 1], sig_cam[:, 1, 2], sig_cam[:, 2, 2]

    t00 = j00 * s00 + j02 * s02
    t01 = j00 * s01 + j02 * s12
    t02 = j00 * s02 + j02 * s22
    t11 = j11 * s11 + j12 * s12
    t12 = j11 * s12 + j12 * s22

    a = (t00 * j00 + t02 * j02) + 0.3
    b = (t01 * j11 + t02 * j12)
    c = (t11 * j11 + t12 * j12) + 0.3

    mid = 0.5 * (a + c)
    det = (a * c - b * b).clamp(min=1e-6)
    disc = torch.sqrt((mid * mid - det).clamp(min=1e-6))
    lam1_raw = mid + disc
    lam2_raw = (mid - disc).clamp(min=0.1)

    vx = b
    vy = lam1_raw - a
    norm = torch.sqrt(vx * vx + vy * vy)
    deg = norm < 1e-6
    vx = torch.where(deg, torch.ones_like(vx), vx / (norm + 1e-8))
    vy = torch.where(deg, torch.zeros_like(vy), vy / (norm + 1e-8))

    r1 = (3.0 * torch.sqrt(lam1_raw.clamp(min=0.1))).clamp(max=165.0)
    r2 = (3.0 * torch.sqrt(lam2_raw)).clamp(max=165.0)
    ax1_x, ax1_y = vx * r1, vy * r1
    ax2_x, ax2_y = -vy * r2, vx * r2

    ndc_z = ((far + near) / (far - near) - (2.0 * far * near) / ((far - near) * tz)).clamp(-0.999, 0.999)
    tz_m_ord = tz / u

    inst = torch.stack([u_px, v_px, ax1_x, ax1_y, ax2_x, ax2_y, c_rgb[:, 0], c_rgb[:, 1], c_rgb[:, 2], c_a, ndc_z, tz_m_ord], dim=1)
    return inst.contiguous().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "work" / "scene01"))
    ap.add_argument("--fused-sub", type=str, default="sfm_fused_v3_1_1")
    ap.add_argument("--atlas-sub", type=str, default="ground_atlas_v3_1_1")
    ap.add_argument("--splats-sub", type=str, default="splats_v3_1_1")
    ap.add_argument("--out-sub", type=str, default="chase_v3_1_1")
    ap.add_argument("--glb", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    args = ap.parse_args()

    fused_dir = args.work_dir / args.fused_sub
    atlas_dir = args.work_dir / args.atlas_sub
    ply_path = args.work_dir / args.splats_sub / "scene.ply"
    out_root = args.work_dir / args.out_sub

    dirs = {
        "pre_difix": out_root / "pre_difix",
        "road_mask": out_root / "road_mask",
        "depth": out_root / "depth",
        "overlay_ego": out_root / "overlay_ego",
        "nodifix": out_root / "nodifix_frames",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    traj = json.loads((fused_dir / "ground_and_chase.json").read_text(encoding="utf-8"))
    atlas_meta = json.loads((atlas_dir / "atlas_meta.json").read_text(encoding="utf-8"))

    u = float(traj["unit_per_meter"])
    n_up = np.array(traj["ground_normal"], dtype=np.float64)
    vfov = float(traj["vfov_deg"])
    fps = float(traj["out_fps"])

    W, H = args.width, args.height
    fy = H / (2.0 * math.tan(math.radians(vfov) / 2.0))
    fx = fy
    cx, cy = W / 2.0, H / 2.0
    near, far = 0.3 * u, 260.0 * u

    xyz_obj, sig_obj, rgb_obj, a_obj = load_cleaned_ply(ply_path, atlas_meta, atlas_dir=atlas_dir, drop_road_splats=True)
    opaque_v, glass_v = load_vehicle_proxy_mesh(args.glb)

    ctx = moderngl.create_standalone_context()
    prog_sky = ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
    prog_atlas = ctx.program(vertex_shader=MESH_VERT, fragment_shader=ATLAS_FRAG)
    prog_rdm = ctx.program(vertex_shader=MESH_VERT, fragment_shader=ROAD_MASK_DEPTH_FRAG)
    prog_splat = ctx.program(vertex_shader=SPLAT_VERT, fragment_shader=SPLAT_FRAG)
    prog_splat_dep = ctx.program(vertex_shader=SPLAT_DEPTH_VERT, fragment_shader=SPLAT_DEPTH_FRAG)
    prog_car = ctx.program(vertex_shader=CAR_VERT, fragment_shader=CAR_FRAG)
    prog_flat = ctx.program(vertex_shader=FLAT_VERT, fragment_shader=FLAT_FRAG)

    sky_rgb = np.array(traj.get("mean_sky_rgb", [134.0, 148.0, 186.0]), dtype=np.float32) / 255.0
    sky_hor = np.clip(sky_rgb * 0.55 + np.array([0.42, 0.44, 0.46], dtype=np.float32), 0.0, 1.0)
    gnd_hor = np.array([0.48, 0.52, 0.50], dtype=np.float32)

    prog_sky["u_res"].value = (float(W), float(H))
    prog_sky["u_intr"].value = (float(fx), float(fy), float(cx), float(cy))
    prog_sky["u_up"].value = tuple(float(x) for x in n_up)
    prog_sky["u_sky_top"].value = tuple(float(x) for x in sky_rgb)
    prog_sky["u_sky_hor"].value = tuple(float(x) for x in sky_hor)
    prog_sky["u_gnd_hor"].value = tuple(float(x) for x in gnd_hor)

    prog_atlas["u_fog_col"].value = tuple(float(x) for x in sky_hor)
    prog_atlas["u_inv_u"].value = float(1.0 / u)
    prog_rdm["u_inv_u"].value = float(1.0 / u)
    prog_splat["u_res"].value = (float(W), float(H))
    prog_splat_dep["u_res"].value = (float(W), float(H))

    sun_dir = n_up * 0.80 + np.array(traj["ground_ex"]) * 0.35 + np.array(traj["ground_ey"]) * 0.45
    sun_dir /= np.linalg.norm(sun_dir)
    prog_car["u_up"].value = tuple(float(x) for x in n_up)
    prog_car["u_sun_dir"].value = tuple(float(x) for x in sun_dir)
    prog_car["u_sky_col"].value = tuple(float(x) for x in sky_rgb)
    prog_car["u_u"].value = float(u)

    # Upload 4-Camera Ground Atlas + Road Mask textures
    atlas_bgra = cv2.imread(str(atlas_dir / "atlas_rgba.png"), cv2.IMREAD_UNCHANGED)
    atlas_rgba = cv2.cvtColor(atlas_bgra, cv2.COLOR_BGRA2RGBA)
    obs_bin = (atlas_rgba[:, :, 3] > 127).astype(np.uint8)
    dist_in = cv2.distanceTransform(obs_bin, cv2.DIST_L2, 5)
    soft_a = np.clip((dist_in - 1.0) / 32.0, 0.0, 1.0)
    atlas_rgba[:, :, 3] = (soft_a * 255.0).astype(np.uint8)
    ah, aw = atlas_rgba.shape[:2]

    tex_atlas = ctx.texture((aw, ah), 4, atlas_rgba.tobytes())
    tex_atlas.build_mipmaps()
    tex_atlas.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    tex_atlas.anisotropy = 16.0

    rm_gray = cv2.imread(str(atlas_dir / "road_mask.png"), cv2.IMREAD_GRAYSCALE)
    tex_rm = ctx.texture((aw, ah), 1, rm_gray.tobytes())
    tex_rm.filter = (moderngl.NEAREST, moderngl.NEAREST)

    ground_verts = build_curved_ground_mesh(atlas_meta, n_strips=240)
    vbo_ground = ctx.buffer(ground_verts.tobytes())
    vao_atlas = ctx.vertex_array(prog_atlas, [(vbo_ground, "3f 2f", "in_pos", "in_uv")])
    vao_rdm = ctx.vertex_array(prog_rdm, [(vbo_ground, "3f 2f", "in_pos", "in_uv")])

    vbo_fs = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32).tobytes())
    vao_sky = ctx.vertex_array(prog_sky, [(vbo_fs, "2f", "in_pos")])
    vbo_quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32).tobytes())

    vbo_opaque = ctx.buffer(opaque_v.tobytes())
    vao_opaque = ctx.vertex_array(prog_car, [(vbo_opaque, "3f 3f 4f 3f", "in_pos", "in_norm", "in_col", "in_mat")])
    vao_glass = None
    if len(glass_v) > 0:
        vbo_glass = ctx.buffer(glass_v.tobytes())
        vao_glass = ctx.vertex_array(prog_car, [(vbo_glass, "3f 3f 4f 3f", "in_pos", "in_norm", "in_col", "in_mat")])

    # World framebuffers
    depth_rb = ctx.depth_renderbuffer((W, H))
    fbo_main_tex = ctx.texture((W, H), 4)
    fbo_main = ctx.framebuffer(color_attachments=[fbo_main_tex], depth_attachment=depth_rb)

    fbo_rdm_tex = ctx.texture((W, H), 4, dtype="f4")
    fbo_rdm_depth = ctx.depth_renderbuffer((W, H))
    fbo_rdm = ctx.framebuffer(color_attachments=[fbo_rdm_tex], depth_attachment=fbo_rdm_depth)

    fbo_obj_tex = ctx.texture((W, H), 4, dtype="f4")
    fbo_obj = ctx.framebuffer(color_attachments=[fbo_obj_tex], depth_attachment=depth_rb)

    # 4x MSAA Ego Overlay FBO -> resolved single-sample FBO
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

    print(f"[v3-04] Rendering {len(frames)} V3 multi-camera chase frames ({W}x{H} @ {fps}fps)...", flush=True)
    for fr in tqdm(frames, desc="V3 Layered Render"):
        idx = int(fr["idx"])
        t_now = float(fr["t"])
        R_cw = np.array(fr["R_cw"], dtype=np.float64)
        t_cw = np.array(fr["t_cw"], dtype=np.float64)
        ego_g = np.array(fr["ego_ground"], dtype=np.float64)
        ego_f3 = np.array(fr.get("ego_fwd_3d", fr["ego_fwd"]), dtype=np.float64)
        chase_pos = np.array(fr["chase_pos"], dtype=np.float64)

        mvp = build_colmap_mvp(R_cw, t_cw, fx, fy, cx, cy, W, H, near, far)
        R_wc_cm = R_cw.astype(np.float32)

        # 1. Road mask & curved ground depth
        fbo_rdm.use()
        fbo_rdm.depth_mask = True
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        prog_rdm["u_mvp"].write(mvp.tobytes())
        prog_rdm["u_Rcw"].write(R_cw.T.astype(np.float32).tobytes())
        prog_rdm["u_tcw"].value = tuple(float(x) for x in t_cw)
        tex_atlas.use(location=0)
        tex_rm.use(location=1)
        prog_rdm["u_tex"].value = 0
        prog_rdm["u_road_mask"].value = 1
        vao_rdm.render(moderngl.TRIANGLES)

        rdm_raw = np.flipud(np.frombuffer(fbo_rdm.read(components=4, dtype="f4"), dtype=np.float32).reshape(H, W, 4))
        observed_road_bool = rdm_raw[:, :, 0] > 0.5
        ground_depth_m = rdm_raw[:, :, 1]

        # 2. Sky + 4-Camera Curved Ground Atlas + 4-Camera 3DGS
        fbo_main.use()
        fbo_main.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        prog_sky["u_Rwc"].write(R_wc_cm.tobytes())
        vao_sky.render(moderngl.TRIANGLES)

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo_main.depth_mask = True
        prog_atlas["u_mvp"].write(mvp.tobytes())
        prog_atlas["u_Rcw"].write(R_cw.T.astype(np.float32).tobytes())
        prog_atlas["u_tcw"].value = tuple(float(x) for x in t_cw)
        tex_atlas.use(location=0)
        prog_atlas["u_tex"].value = 0
        vao_atlas.render(moderngl.TRIANGLES)

        inst_obj = project_splats_with_depth(xyz_obj, sig_obj, rgb_obj, a_obj, R_cw, t_cw, fx, fy, cx, cy, W, H, u, near, far)
        render_splat_layer(fbo_main, inst_obj)
        pre_difix_rgb = np.flipud(np.frombuffer(fbo_main.read(components=3), dtype=np.uint8).reshape(H, W, 3))

        obj_depth_m, obj_cov = render_splat_depth_cov(fbo_obj, inst_obj)
        scene_depth_m = np.where((obj_cov > 0.45) & (obj_depth_m > 0.3), obj_depth_m, ground_depth_m)
        visible_road_u8 = (observed_road_bool & (obj_cov < 0.08)).astype(np.uint8) * 255

        # 3. 4x MSAA 3D Vehicle Proxy + Contact Shadow + Blue Trajectory Ribbon
        left = np.cross(n_up, ego_f3)
        left /= np.linalg.norm(left) + 1e-9
        up_loc = np.cross(ego_f3, left)
        up_loc /= np.linalg.norm(up_loc) + 1e-9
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

        # Premultiplied-alpha Porter-Duff OVER for nodifix preview
        a_ov = ego_rgba[:, :, 3:4].astype(np.float32) / 255.0
        nodifix_rgb = np.clip(pre_difix_rgb.astype(np.float32) * (1.0 - a_ov) + ego_rgba[:, :, :3].astype(np.float32), 0, 255).astype(np.uint8)

        cv2.imwrite(str(dirs["pre_difix"] / f"chase_{idx:04d}.png"), cv2.cvtColor(pre_difix_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(dirs["road_mask"] / f"chase_{idx:04d}.png"), visible_road_u8)
        np.save(str(dirs["depth"] / f"chase_{idx:04d}.npy"), scene_depth_m.astype(np.float16))
        cv2.imwrite(str(dirs["overlay_ego"] / f"chase_{idx:04d}.png"), cv2.cvtColor(ego_rgba, cv2.COLOR_RGBA2BGRA))
        cv2.imwrite(str(dirs["nodifix"] / f"chase_{idx:04d}.png"), cv2.cvtColor(nodifix_rgb, cv2.COLOR_RGB2BGR))

    mp4_nodif = out_root / "dashcam_4d_v3_nodifix.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(int(round(fps))),
        "-i", str(dirs["nodifix"] / "chase_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
        str(mp4_nodif),
    ], check=True)
    print(f"[v3-04] V3 layered render complete -> {mp4_nodif}", flush=True)


if __name__ == "__main__":
    main()
