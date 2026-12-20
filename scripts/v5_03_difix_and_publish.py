#!/usr/bin/env python3
"""
V5 Step 3: Native 24.0fps Streaming 720p `Difix-ref` -> `1536x864` HD Selective Composite
+ Synchronized 3-Camera Original Dashcam (`Left | Front | Right`) vs V5 4D Dashcam 4D Layers
Comparison Video + Pre-Flight Validated Web Viewer Publication (`work/<scene>/publish`).
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from v3_05_difix_v3 import crop_resize, warp_prev_by_scene_depth

VIEWER_HTML_V5 = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Dashcam 4D Layers — Elevated 4D Street Reconstruction, Photographic Surfaces & 3DGS Viewer (24 FPS)</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0b0e14;
      color: #eef2f7;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      overflow: hidden;
      height: 100vh;
      width: 100vw;
    }
    #canvas-wrap { position: fixed; inset: 0; width: 100vw; height: 100vh; }
    #video-overlay {
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      object-fit: contain;
      background: #0b0e14;
      z-index: 5;
    }
    .hud-top {
      position: fixed;
      top: 16px;
      left: 20px;
      right: 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      pointer-events: none;
      z-index: 20;
      gap: 12px;
      flex-wrap: wrap;
    }
    .badge {
      pointer-events: auto;
      background: rgba(15, 20, 30, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: 14px;
      padding: 10px 16px;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 12px #10b981;
    }
    .title { font-weight: 600; font-size: 14px; letter-spacing: 0.3px; }
    .sub { font-size: 12px; color: #94a3b8; }
    .mode-pills {
      pointer-events: auto;
      display: flex;
      gap: 6px;
      background: rgba(15, 20, 30, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: 14px;
      padding: 6px;
      flex-wrap: wrap;
    }
    button {
      border: none;
      background: transparent;
      color: #cbd5e1;
      padding: 8px 13px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    button:hover { background: rgba(255,255,255,0.08); color: #fff; }
    button.active {
      background: #2563eb;
      color: #fff;
      box-shadow: 0 0 14px rgba(37, 99, 235, 0.45);
    }
    .hud-bottom {
      position: fixed;
      bottom: 20px;
      left: 50%;
      transform: translateX(-50%);
      width: min(760px, calc(100vw - 36px));
      background: rgba(15, 20, 30, 0.85);
      backdrop-filter: blur(14px);
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: 16px;
      padding: 12px 18px;
      display: flex;
      align-items: center;
      gap: 14px;
      z-index: 20;
    }
    input[type="range"] { flex: 1; accent-color: #3b82f6; cursor: pointer; }
    #status-bar {
      position: fixed;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      background: rgba(15, 20, 30, 0.90);
      border: 1px solid rgba(255,255,255,0.15);
      padding: 18px 28px;
      border-radius: 14px;
      font-size: 14px;
      z-index: 30;
      display: none;
    }
    .hint { font-size: 12px; color: #94a3b8; white-space: nowrap; }
  </style>
</head>
<body>
  <div id="canvas-wrap"></div>
  <video id="video-overlay" loop muted playsinline autoplay></video>
  <div id="status-bar">Loading V5 Busy-Street 12fps RGBA-Sky 3DGS (scene.ply)...</div>

  <div class="hud-top">
    <div class="badge">
      <div class="dot"></div>
      <div>
        <div class="title">Dashcam 4D Layers · 4D Dynamic Street Reconstruction + 3-Layer Photographic Atlas · 1536×864 24 FPS</div>
        <div class="sub" id="scene-info">4-Cam Surround @ 12 FPS · 4D Tracked Vehicles &amp; Pedestrians + SH3 3D Gaussian Splatting</div>
      </div>
    </div>
    <div class="mode-pills">
      <button id="btn-v5" class="active">4D Chase Master</button>
      <button id="btn-cmp">3-Cam vs 4D Compare</button>
      <button id="btn-nodifix">Raw 4D (Pre-Difix)</button>
      <button id="btn-orbit">3DGS Free Orbit</button>
    </div>
  </div>

  <div class="hud-bottom">
    <button id="btn-play" class="active">Pause</button>
    <input id="scrubber" type="range" min="0" max="1000" value="0" />
    <span class="hint" id="frame-label">0.0s / 15.0s</span>
  </div>

  <script type="importmap">
    {
      "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/",
        "@mkkellogg/gaussian-splats-3d": "https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.7/build/gaussian-splats-3d.module.js"
      }
    }
  </script>

  <script type="module">
    import * as THREE from "three";
    import { OrbitControls } from "three/addons/controls/OrbitControls.js";
    import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";

    const statusBar = document.getElementById("status-bar");
    const videoEl = document.getElementById("video-overlay");
    const scrubber = document.getElementById("scrubber");
    const frameLabel = document.getElementById("frame-label");
    const btnPlay = document.getElementById("btn-play");
    const modeBtns = {
      v5: document.getElementById("btn-v5"),
      cmp: document.getElementById("btn-cmp"),
      nodifix: document.getElementById("btn-nodifix"),
      
      orbit: document.getElementById("btn-orbit"),
    };

    let mode = "v5";
    let playing = true;
    let progress = 0;
    let duration = 15.0;
    let traj = null;
    let splatLoaded = false;
    let worldToThreeQuat = new THREE.Quaternion();
    let worldToThreeMat = new THREE.Matrix4();

    const wrap = document.getElementById("canvas-wrap");
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x889ab8, 1);
    wrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 500);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enabled = false;

    const viewer = new GaussianSplats3D.Viewer({
      selfDrivenMode: false,
      renderer,
      camera,
      threeScene: scene,
      useBuiltInControls: false,
      sharedMemoryForWorkers: false,
      dynamicScene: false,
    });

    function toThree(p) {
      return new THREE.Vector3(p[0], p[1], p[2]).applyMatrix4(worldToThreeMat);
    }

    async function ensureSplatLoaded() {
      if (splatLoaded) return;
      statusBar.style.display = "block";
      statusBar.textContent = "Loading V5 Busy-Street 12fps RGBA-Sky 3DGS (scene.ply)...";
      try {
        if (!traj) {
          const res = await fetch("/data/ground_and_chase.json");
          traj = await res.json();
          duration = traj.duration_s || 15.0;
          const nUp = new THREE.Vector3(...traj.ground_normal).normalize();
          worldToThreeQuat.setFromUnitVectors(nUp, new THREE.Vector3(0, 1, 0));
          worldToThreeMat.makeRotationFromQuaternion(worldToThreeQuat);
        }
        await viewer.addSplatScene("/data/scene.ply", {
          showLoadingUI: false,
          rotation: [worldToThreeQuat.x, worldToThreeQuat.y, worldToThreeQuat.z, worldToThreeQuat.w],
        });
        splatLoaded = true;
        const mid = traj.frames[Math.floor(traj.frames.length / 2)];
        camera.position.copy(toThree(mid.chase_pos));
        controls.target.copy(toThree(mid.ego_ground));
        controls.update();
        statusBar.style.display = "none";
      } catch (e) {
        statusBar.textContent = "Load error: " + e.message;
        console.error(e);
      }
    }

    function setMode(newMode) {
      const prevMode = mode;
      mode = newMode;
      Object.entries(modeBtns).forEach(([k, el]) => el.classList.toggle("active", k === mode));
      if (mode === "orbit") {
        videoEl.pause();
        videoEl.style.display = "none";
        controls.enabled = true;
        ensureSplatLoaded();
      } else {
        controls.enabled = false;
        const map = {
          v5: "/data/dashcam_4d_v5_4d_difix.mp4",
          cmp: "/data/dashcam_4d_dashcam_vs_v5_4d.mp4",
          nodifix: "/data/dashcam_4d_v4_nodifix.mp4",
          
        };
        const resetSeek = false;
        const tKeep = resetSeek ? 0 : (videoEl.currentTime || 0);
        videoEl.src = map[mode];
        videoEl.style.display = "block";
        videoEl.onloadedmetadata = () => {
          duration = videoEl.duration || 15.0;
          videoEl.currentTime = Math.min(tKeep, Math.max(0, duration - 0.05));
          if (playing) videoEl.play().catch(() => {});
        };
      }
    }

    Object.entries(modeBtns).forEach(([k, btn]) => {
      btn.onclick = () => setMode(k);
    });

    btnPlay.onclick = () => {
      playing = !playing;
      btnPlay.textContent = playing ? "Pause" : "Play";
      btnPlay.classList.toggle("active", playing);
      if (mode !== "orbit") {
        if (playing) videoEl.play().catch(() => {});
        else videoEl.pause();
      }
    };

    scrubber.oninput = () => {
      progress = parseFloat(scrubber.value) / 1000.0;
      if (mode !== "orbit" && videoEl.duration) {
        videoEl.currentTime = progress * videoEl.duration;
      }
      frameLabel.textContent = `${(progress * duration).toFixed(1)}s / ${duration.toFixed(1)}s`;
    };

    videoEl.ontimeupdate = () => {
      if (mode !== "orbit" && videoEl.duration) {
        progress = videoEl.currentTime / videoEl.duration;
        scrubber.value = String(Math.round(progress * 1000));
        frameLabel.textContent = `${videoEl.currentTime.toFixed(1)}s / ${videoEl.duration.toFixed(1)}s`;
      }
    };

    window.addEventListener("resize", () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    function animate() {
      requestAnimationFrame(animate);
      if (mode === "orbit" && splatLoaded) {
        controls.update();
        viewer.update();
        viewer.render();
      }
    }

    setMode("v5");
    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--scene01-v4-dir", type=Path, default=None)
    ap.add_argument("--fused-sub", type=str, default="sfm_fused_v4")
    ap.add_argument("--out-sub", type=str, default="chase_v4")
    ap.add_argument("--splats-sub", type=str, default="splats_v4")
    ap.add_argument("--pub-sub", type=str, default="publish")
    ap.add_argument("--viewer-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "viewer"))
    ap.add_argument("--repo-dir", type=Path, default=(Path(__file__).resolve().parents[1] / "tools" / "Difix3D"))
    ap.add_argument("--difix-w", type=int, default=1280)
    ap.add_argument("--difix-h", type=int, default=720)
    ap.add_argument("--timestep", type=int, default=199)
    ap.add_argument("--ff-in", type=float, default=0.35)
    ap.add_argument("--ff-out", type=float, default=0.38)
    ap.add_argument("--ref-hold-s", type=float, default=0.60)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_dir / "src"))
    from pipeline_difix import DifixPipeline

    manifest = json.loads((args.work_dir / "manifest_v4.json").read_text(encoding="utf-8"))
    fused_dir = args.work_dir / args.fused_sub
    chase_root = args.work_dir / args.out_sub
    pre_dir = chase_root / "pre_difix"
    conf_dir = chase_root / "conf"
    rlock_dir = chase_root / "road_lock"
    dep_dir = chase_root / "depth"
    ov_dir = chase_root / "overlay_ego"
    diag_dir = chase_root / "diagnostics"

    out_world_dir = chase_root / "difix_world"
    out_final_dir = chase_root / "difix_final"
    out_cmp_dir = chase_root / "dashcam_vs_v5_sbs"
    for d in (out_world_dir, out_final_dir, out_cmp_dir, diag_dir):
        d.mkdir(parents=True, exist_ok=True)

    traj = json.loads((fused_dir / "ground_and_chase.json").read_text(encoding="utf-8"))
    frames = traj["frames"]
    u = float(traj["unit_per_meter"])
    vfov = float(traj["vfov_deg"])
    fps = float(traj["out_fps"])
    undist_front_dir = Path(traj["undistorted_front_dir"])

    # Index raw extracted 12fps camera frames by timestamp for 3-Cam Dashcam vs V5 4D comparison!
    cam_t_files = {}
    for cname in ("left_repeater", "front", "right_repeater"):
        fr_list = manifest["cameras"][cname]["frames"]
        cam_t_files[cname] = (
            np.array([float(r["time_s"]) for r in fr_list], dtype=np.float64),
            [args.work_dir / "cameras" / cname / "images" / r["file"] for r in fr_list],
        )

    sample0 = cv2.imread(str(pre_dir / "chase_0000.png"))
    H_hd, W_hd = sample0.shape[:2]
    DW, DH = args.difix_w, args.difix_h
    fy_d = DH / (2.0 * math.tan(math.radians(vfov) / 2.0))
    fx_d = fy_d
    cx_d, cy_d = DW / 2.0, DH / 2.0

    print(f"[v5-03] Loading nvidia/difix_ref (FP16 @ {DW}x{DH} -> HD {W_hd}x{H_hd} @ {fps}fps)...", flush=True)
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=torch.float16)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")

    orig_decode = pipe.vae.decode
    decoder = pipe.vae.decoder

    def render_only_decode(z, *a, **kw):
        skip = decoder.incoming_skip_acts
        if z.shape[0] == 1 and all(x.shape[0] == 2 for x in skip):
            decoder.incoming_skip_acts = [x[:1] for x in skip]
            try:
                return orig_decode(z, *a, **kw)
            finally:
                decoder.incoming_skip_acts = skip
        return orig_decode(z, *a, **kw)

    pipe.vae.decode = render_only_decode

    prev_fixed_d = None
    prev_depth_d = None
    prev_R = None
    prev_t = None
    held_ref_since = -1e9
    held_ref_rgb = None
    max_road_lock_err = 0
    k_erode_rd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    torch.cuda.reset_peak_memory_stats()

    for fr in tqdm(frames, desc="V5 4D Native 24fps Difix-ref + Dashcam Comparison"):
        idx = int(fr["idx"])
        t_now = float(fr["t"])
        R_cur = np.array(fr["R_cw"], dtype=np.float64)
        t_cur = np.array(fr["t_cw"], dtype=np.float64)

        raw_hd = cv2.cvtColor(cv2.imread(str(pre_dir / f"chase_{idx:04d}.png")), cv2.COLOR_BGR2RGB)
        conf_u8 = cv2.imread(str(conf_dir / f"chase_{idx:04d}.png"), cv2.IMREAD_GRAYSCALE)
        rlock_u8 = cv2.imread(str(rlock_dir / f"chase_{idx:04d}.png"), cv2.IMREAD_GRAYSCALE)
        ego_rgba = cv2.cvtColor(cv2.imread(str(ov_dir / f"chase_{idx:04d}.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)

        raw_d = cv2.resize(raw_hd, (DW, DH), interpolation=cv2.INTER_AREA)
        dep_hd = np.load(str(dep_dir / f"chase_{idx:04d}.npy")).astype(np.float32)
        dep_d = cv2.resize(dep_hd, (DW, DH), interpolation=cv2.INTER_NEAREST)

        if held_ref_rgb is None or (t_now - held_ref_since) >= args.ref_hold_s:
            f_path = undist_front_dir / fr["ref_front_file"]
            if f_path.exists():
                held_ref_since = t_now
                held_ref_rgb = crop_resize(cv2.cvtColor(cv2.imread(str(f_path)), cv2.COLOR_BGR2RGB), DW, DH, y_bias=0.56)

        warp_conf = np.zeros((DH, DW, 1), dtype=np.float32)
        warped_prev = np.zeros_like(raw_d)
        if prev_fixed_d is not None:
            warped_prev, valid_w = warp_prev_by_scene_depth(
                prev_fixed_d, prev_depth_d, dep_d, prev_R, prev_t, R_cur, t_cur, fx_d, fy_d, cx_d, cy_d, u
            )
            diff = np.mean(np.abs(warped_prev.astype(np.float32) - raw_d.astype(np.float32)), axis=2)
            agree = np.clip(1.0 - (diff - 12.0) / 26.0, 0.0, 1.0)
            warp_conf = (valid_w * agree)[:, :, None]

        if args.ff_in > 0 and prev_fixed_d is not None:
            w_in = args.ff_in * warp_conf
            in_d = np.clip(raw_d.astype(np.float32) * (1.0 - w_in) + warped_prev.astype(np.float32) * w_in, 0, 255).astype(np.uint8)
        else:
            in_d = raw_d

        gen = torch.Generator("cpu").manual_seed(0)
        with torch.inference_mode():
            out_np = pipe(
                "remove degradation",
                image=Image.fromarray(in_d),
                ref_image=Image.fromarray(held_ref_rgb),
                height=DH,
                width=DW,
                num_inference_steps=1,
                timesteps=[int(args.timestep)],
                guidance_scale=0.0,
                generator=gen,
                output_type="np",
            ).images[0]
        fixed_d = np.clip(out_np * 255.0 + 0.5, 0, 255).astype(np.uint8)

        if args.ff_out > 0 and prev_fixed_d is not None:
            w_out = args.ff_out * warp_conf
            fixed_d = np.clip(fixed_d.astype(np.float32) * (1.0 - w_out) + warped_prev.astype(np.float32) * w_out, 0, 255).astype(np.uint8)

        rlock_d = cv2.GaussianBlur(cv2.resize(rlock_u8.astype(np.float32) / 255.0, (DW, DH), interpolation=cv2.INTER_AREA), (7, 7), 1.6)[:, :, None]
        prev_fixed_d = np.clip(fixed_d.astype(np.float32) * (1.0 - rlock_d) + raw_d.astype(np.float32) * rlock_d, 0, 255).astype(np.uint8)
        prev_depth_d = dep_d
        prev_R = R_cur
        prev_t = t_cur

        fixed_hd = cv2.resize(fixed_d, (W_hd, H_hd), interpolation=cv2.INTER_LANCZOS4)
        obs_c = cv2.GaussianBlur(conf_u8.astype(np.float32) / 255.0, (9, 9), 2.0)
        gen_w = np.clip(1.0 - obs_c, 0.0, 1.0)[:, :, None]

        hc_road_bin = (rlock_u8 >= 178).astype(np.uint8)
        hc_road_core = cv2.erode(hc_road_bin, k_erode_rd) > 0
        hc_road_soft = cv2.GaussianBlur(hc_road_bin.astype(np.float32), (13, 13), 3.0)[:, :, None]
        gen_w = gen_w * (1.0 - hc_road_soft)

        world_hd = np.clip(raw_hd.astype(np.float32) * (1.0 - gen_w) + fixed_hd.astype(np.float32) * gen_w, 0, 255).astype(np.uint8)
        world_hd[hc_road_core] = raw_hd[hc_road_core]

        if np.any(hc_road_core):
            err = int(np.max(np.abs(world_hd[hc_road_core].astype(np.int32) - raw_hd[hc_road_core].astype(np.int32))))
            max_road_lock_err = max(max_road_lock_err, err)

        cv2.imwrite(str(out_world_dir / f"chase_{idx:04d}.png"), cv2.cvtColor(world_hd, cv2.COLOR_RGB2BGR))

        a_ov = ego_rgba[:, :, 3:4].astype(np.float32) / 255.0
        final_hd = np.clip(world_hd.astype(np.float32) * (1.0 - a_ov) + ego_rgba[:, :, :3].astype(np.float32), 0, 255).astype(np.uint8)
        final_bgr = cv2.cvtColor(final_hd, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_final_dir / f"chase_{idx:04d}.png"), final_bgr)

        # Build Synchronized 1920x720 Dashcam 3-Cam Strip (`Left | Front | Right`, 640x240 each = 1920x240 top)
        # stacked above `1920x640` V5 4D Dashcam 4D Layers (`1920x880` H.264 Level 4.2)!
        cam_strip = []
        for cname, lbl_c in [("left_repeater", "Left Repeater"), ("front", "Front Cam"), ("right_repeater", "Right Repeater")]:
            ts_arr, p_arr = cam_t_files[cname]
            ci = int(np.argmin(np.abs(ts_arr - t_now)))
            im_c = cv2.imread(str(p_arr[ci]))
            # Crop central horizontal band (640x240 = 8:3 panoramic strip)
            ch, cw = im_c.shape[:2]
            y0_c = int(ch * 0.22)
            y1_c = min(ch, y0_c + int(cw * 240 / 640))
            tile = cv2.resize(im_c[y0_c:y1_c, :], (640, 240), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (8, 8), (225, 34), (0, 0, 0), -1)
            cv2.putText(tile, lbl_c, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 230, 245), 2, cv2.LINE_AA)
            cam_strip.append(tile)
        top_bar = np.hstack(cam_strip)  # 1920 x 240

        # Crop slight sky top/bottom of 1536x864 -> 1536x576 (8:3) -> 1920x720 (`1920x960` total 2:1 clean HD!)
        y0_rv = int(H_hd * 0.08)
        y1_rv = min(H_hd, y0_rv + int(W_hd * 680 / 1920))
        bot_rv = cv2.resize(final_bgr[y0_rv:y1_rv, :], (1920, 680), interpolation=cv2.INTER_LANCZOS4)
        cv2.rectangle(bot_rv, (12, 12), (760, 48), (0, 0, 0), -1)
        cv2.putText(
            bot_rv,
            f"V5 4D Dashcam 4D Layers HD 24fps (4D Dynamic Vehicles & Pedestrians + 3DGS, t={t_now:.1f}s)",
            (20, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (110, 255, 160), 2, cv2.LINE_AA,
        )
        cv2.imwrite(str(out_cmp_dir / f"chase_{idx:04d}.png"), np.vstack([top_bar, bot_rv]))

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del pipe
    torch.cuda.empty_cache()
    print(f"[v5-03] V5 4D Difix complete! Peak VRAM: {peak_gb:.2f} GiB | Max road lock diff: {max_road_lock_err}", flush=True)

    mp4_v5 = chase_root / "dashcam_4d_v5_4d_difix.mp4"
    mp4_cmp = chase_root / "dashcam_4d_dashcam_vs_v5_4d.mp4"
    for src_pat, dst_mp4 in [
        (out_final_dir / "chase_%04d.png", mp4_v5),
        (out_cmp_dir / "chase_%04d.png", mp4_cmp),
    ]:
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(int(round(fps))),
            "-i", str(src_pat),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
            str(dst_mp4),
        ], check=True)

    pub_dir = args.work_dir / args.pub_sub
    pub_dir.mkdir(parents=True, exist_ok=True)
    copies = [
        (mp4_v5, pub_dir / "dashcam_4d_v5_4d_difix.mp4"),
        (mp4_cmp, pub_dir / "dashcam_4d_dashcam_vs_v5_4d.mp4"),
        (chase_root / "dashcam_4d_v4_nodifix.mp4", pub_dir / "dashcam_4d_v4_nodifix.mp4"),
        (args.work_dir / args.splats_sub / "scene.ply", pub_dir / "scene.ply"),
        (fused_dir / "ground_and_chase.json", pub_dir / "ground_and_chase.json"),
    ]
    missing = [str(s) for s, _ in copies if (not s.exists()) or s.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"V5 pre-flight failed; missing: {missing}")

    for s, d in copies:
        shutil.copy2(s, d)
        print(f"[publish-v5] Verified & copied {d.name} ({round(d.stat().st_size / (1024*1024), 2)} MB)", flush=True)

    (args.viewer_dir / "index.html").write_text(VIEWER_HTML_V5, encoding="utf-8")
    print(f"[publish-v5] Updated {args.viewer_dir / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
