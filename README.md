# Dashcam 4D Layers

### Four cameras. One drive. A viewpoint that never existed.

Turn ordinary 4-camera surround-dashcam videos into a dynamic, free-viewpoint 4D street world — an independent open-source research pipeline inspired by modern automotive 3D *"reality view"* surround visualizations, replaying the entire drive from an elevated third-person chase camera above and behind the vehicle.

**4 asynchronous MP4s · 12 FPS multi-cam reconstruction · 24 FPS HD playback · Single 12 GB consumer GPU**

**No LiDAR. No CAN bus. No IMU/GPS telemetry.**

[简体中文完整文档 (Chinese Guide)](README.zh-CN.md) · [Why 5 Layers?](#why-is-moving-the-camera-so-hard) · [Architecture Flowcharts](#system-architecture) · [Layer Breakdown](#build-the-world-layer-by-layer) · [Quick Start](#quick-start) · [Licenses & Notices](THIRD_PARTY_NOTICES.md)

![Synchronized surround dashcam views reconstructed into an elevated 4D chase world](docs/media/hero_3cam_to_4d.gif)

> **Verified Single-GPU Reconstruction (RTX 5070 12 GB)**
> - **25-second urban waterfront turn**: `1,392` calibrated 4-cam views · `413,886` multi-view verified 3D seeds · `1,609,582` SH-degree-3 Gaussians · `24` tracked vehicle trajectories · `386` pedestrian sprite tracks · `600` frames @ `1536×864` 24 FPS
> - **15-second busy street baseline**: `939` calibrated 4-cam views · `602,904` SH3 Gaussians · `201.8 m` reconstructed trajectory · `5.71 GiB` PyTorch peak allocated VRAM during temporal refinement

---

## 中文简介

**四路行车记录仪，一个从未拍摄过的视角。**

`Dashcam 4D Layers` 将普通四路环视行车记录仪的 `.mp4` 视频（前、后、左翼子板、右翼子板），在**完全没有激光雷达（LiDAR）、没有 CAN 总线车速、也没有 IMU/GPS 遥测**的纯视觉条件下，在一张 **12 GB 消费级显卡**上离线重建为可从车后高空追车视角回放的动态三维街景。

针对单目/低机位视频升高视角时的核心痛点（路面拉伸、动态车流残影、反光玻璃空洞、高空外推伪影与逐帧修复闪烁），本项目将重建拆解为职责清晰的 **五层混合架构（5-Layer Hybrid Architecture）**。👉 **[点击阅读完整中文架构说明与复现指南](README.zh-CN.md)**

---

## Build the World, Layer by Layer

Instead of forcing one monolithic static radiance field to explain flat asphalt, reflective glass, moving traffic, and un-observed elevated angles simultaneously, **Dashcam 4D Layers** decomposes the scene into five specialized stages:

![Five-layer progressive reconstruction breakdown](docs/media/layers_breakdown.gif)

| Showcase: 90° Urban Turn Parallax | Showcase: 4D Pedestrians & Locked Road Paint |
|:---:|:---:|
| ![90-degree right turn under landmark sign](docs/media/turn_90deg_landmark.gif) | ![4D walking pedestrians occluded behind 3DGS trees](docs/media/street_4d_actors_palms.gif) |
| *Smooth 90° intersection turn with multi-camera rig fusion, curved trajectory ribbon, and 3D storefront parallax.* | *Hardware Z-depth occlusion between 3DGS palm/street trees, 4D walking pedestrians, and crisp `KEEP CLEAR` asphalt markings.* |

---

## Why Is Moving the Camera So Hard?

Consumer dashcams observe the street from roughly **1.0–1.4 meters** above the asphalt. Move the virtual camera up to **3.0+ meters** and **9.5 meters behind** the vehicle, and naive 3D Gaussian Splatting breaks down in four ways at once:

```mermaid
flowchart LR
    A["Low-Mounted 4-Cam Dashcams<br/>(Approx. 1.0 - 1.4 m Height)"] --> B["Elevated Virtual Chase Camera<br/>(3.0 m High · 9.5 m Behind)"]

    B --> C["Stretched Asphalt &<br/>Warped Lane Paint"]
    B --> D["Translucent Ghost Trails<br/>from Moving Traffic"]
    B --> E["Sky Bleed & Holes on<br/>Glass / Weak-Texture Walls"]
    B --> F["Lane-Line Flicker in<br/>Neural Frame Repair"]

    C --> G["L3: 3.5 cm/px Ortho<br/>Photographic Ground Atlas"]
    D --> H["L4: Independent 4D Ground-Ray<br/>Vehicles & Pedestrian Sprites"]
    E --> I["L2: Adjacent-View Verified<br/>Depth Anything V2 Dense Seeds"]
    F --> J["L5: Depth-Warped Temporal<br/>Difix-ref + Road-Core Pixel Lock"]

    G --> K["Depth-Aware 4x MSAA<br/>Hybrid Compositor"]
    H --> K
    I --> K
    J --> K
    K --> L["Crisp 1536x864 @ 24 FPS<br/>4D Chase World"]

    classDef problem fill:#7f1d1d,stroke:#f87171,color:#ffffff
    classDef solution fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef result fill:#1e3a8a,stroke:#60a5fa,color:#ffffff

    class C,D,E,F problem
    class G,H,I,J solution
    class K,L result
```

| Failure Mode in Naive Dashcam 3DGS | Why It Happens Physically | How `Dashcam 4D Layers` Solves It |
|---|---|---|
| **Diagonal road stretching & blurry lane paint** | Grazing-angle rays at 1.35 m height have extreme perspective foreshortening; anisotropic Gaussians smear when viewed from 3 m high. | **L3 Photographic Road & Sidewalk Atlas (`3.5 cm/px`)**: Multi-view photometrically consistent asphalt/sidewalk ortho-projection on a curved 2D elevation profile, stripping redundant flat-road splats. |
| **Ghost vehicles & smeared pedestrians** | Moving actors violate static multi-view epipolar consistency during 3DGS optimization. | **L1 + L4 Dynamic Decoupling**: SegFormer + YOLO + Lucas–Kanade optical flow separate moving vs. persistent parked cars; moving traffic & pedestrians are lifted into metric 3D tracks at 24 FPS. |
| **Holes & sky-bleed on reflective glass facades** | COLMAP SIFT extracts almost zero keypoints on specular curtain walls; elevated views expose unseeded gaps. | **L2 Verified Monocular Depth Seeds**: `Depth Anything V2` inverse depth is RANSAC+IRLS aligned to SfM metric anchors and verified across adjacent keyframes (`<= 8%` depth disagreement) before `0.12 m` voxel injection. |
| **Submodel mismatch across auxiliary cameras** | Side repeaters can split into multiple SfM submodels with incompatible focal-length distortion vs. extrinsic alignment. | **L1 Matched-Submodel Re-Undistortion**: Rig calibration verifies rigid lever-arm + rotation consistency on held-out frames and forces matched intrinsics/extrinsics across all semantic & mask layers. |
| **Generative hallucination / shimmering road markings** | Diffusion/single-step enhancers alter sharp observed lane text (`KEEP CLEAR`, crosswalks) frame-to-frame. | **L5 Temporal Depth-Reprojected `Difix-ref` + Road-Core Lock**: Confidence-weighted blending with scene-depth optical warping and exact pixel restoration on high-confidence observed asphalt (`Max road lock diff = 0` pre-encoding). |

---

## System Architecture

### End-to-End 5-Layer Pipeline

```mermaid
flowchart TD
    A["4 Asynchronous Surround Dashcam MP4s<br/>(Front · Rear · Left Fender · Right Fender)"] --> B["12 FPS Extraction & MP4 PTS Diagnostics<br/>(v4_01_extract_12fps.py)"]
    B --> C["Semantic + Instance + Optical-Flow Decoupling<br/>(SegFormer-B2 + YOLO + Lucas-Kanade Flow)"]
    C --> D["4-Channel Visibility Masks<br/>(Sky Alpha · Ego Body · Moving Ignore · Parked Static)"]

    subgraph GEO["L1 · Multi-Camera Rig Geometry & Metric Ground"]
        E["Per-Camera Sequential COLMAP SfM"] --> F["Matched-Submodel Rigid Rig Fusion<br/>& Sub-Frame Time-Offset Alignment"]
        F --> G["Curved 2D Road Elevation Profile<br/>z_road(s, l) & Metric Scale (unit/m)"]
        G --> H["Road-Paint High-Pass NCC Verification<br/>& 24 FPS Elevated Chase Trajectory"]
    end

    D --> E

    subgraph GS["L2 · Static SH3 Gaussian World"]
        J["Sparse SfM 3D Anchors<br/>(154k Verified Points)"] -.-> K["Optional: Depth Anything V2<br/>RANSAC + IRLS Metric Inverse-Depth Fit"]
        K --> L["Adjacent-Keyframe Depth Consistency<br/>(<= 8% Rel. Error + Silhouette Edge Filter)"]
        L --> M["0.12 m Voxel Dedup & Gap Injection<br/>(+260k Novel Surface Seeds -> 414k Total)"]
        J --> N["Brush SH-Degree-3 Gaussian Training<br/>(RGBA Sky Transparency + Dynamic Ignore Masks)"]
        M --> N
        N --> O["Clean Static Environment Splats<br/>(scene.ply · 0.6M - 1.6M Splats)"]
    end

    subgraph PHOTO["L3 · Three-Layer Photographic Surfaces"]
        P["Multi-View Photometric Consistency Projection"] --> Q["Strict-Asphalt Road Atlas (3.5 cm/px)"]
        P --> R["Raised +15 cm Curb & Sidewalk Atlas (3.5 cm/px)"]
        P --> S["RANSAC Vertical Building Facade Planes (4.0 cm/px)"]
    end

    subgraph ACT["L4 · Ground-Constrained 4D Dynamic Actors"]
        T["4-Camera Instance Masks & Unshaded Albedo Sampling"] --> U["Curved-Ground Ray Intersection<br/>+ Hybrid Metric-Height Pedestrian Lifting"]
        U --> V["Cross-Camera Space-Time Track Association<br/>(24 FPS Vehicle Proxies & RGBA Pedestrian Sprites)"]
    end

    H --> J
    H --> P
    H --> T
    D --> T

    subgraph COMP["L5 · Hardware Depth-Occluded Render & Road-Locked Refinement"]
        X["ModernGL Layered World Render<br/>(Sky Dome + Curved Atlas + Tall-Occluder 3DGS Depth)"] --> Y["4x MSAA 3D Vehicles, Contact Shadows & Pedestrians<br/>(Hardware Z-Tested Against 3DGS Trees/Poles)"]
        X --> Z["Scene-Depth Temporal Reprojection<br/>+ Spatially Nearest Real Front Reference"]
        Z --> AA["Single-Step FP16 Difix-ref<br/>(Render-Only VAE Skip Decode · < 6 GiB PyTorch VRAM)"]
        AA --> AB["Confidence Blend + Exact Road-Core Pixel Lock<br/>+ Premultiplied-Alpha 4D Actor Composite"]
        Y --> AB
    end

    O --> X
    Q --> X
    R --> X
    S --> X
    V --> Y

    AB --> AC["1536x864 @ 24 FPS Master Video"]
    AB --> AD["Synchronized 3-Cam vs 4D Comparison Video"]
    O --> AE["Interactive WebGL Viewer + 3D Orbit Mode"]

    classDef input fill:#172554,stroke:#60a5fa,color:#ffffff
    classDef geo fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef gs fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef photo fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef actor fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef render fill:#831843,stroke:#f472b6,color:#ffffff
    classDef output fill:#064e3b,stroke:#34d399,color:#ffffff

    class A,B,C,D input
    class E,F,G,H geo
    class J,K,L,M,N,O gs
    class P,Q,R,S photo
    class T,U,V actor
    class X,Y,Z,AA,AB render
    class AC,AD,AE output
```

### How Layer 5 Repairs Disocclusions Without Corrupting Real Road Markings

```mermaid
flowchart LR
    A["Raw 1536x864 World<br/>(Atlas + SH3 3DGS)"] --> E["Temporal Input Fusion"]
    B["Prev Refined Frame<br/>Depth-Warped to Current Pose"] --> E
    E --> F["Single-Step FP16 Difix-ref<br/>(t = 199 · 1280x720)"]
    C["Nearest Real Front Frame<br/>(0.6s Anchor Hold)"] --> F
    F --> G["Confidence-Weighted Blend<br/>(Only Low-Obs / Extrapolated Regions)"]
    A --> G
    G --> H["Exact Road-Core Restoration<br/>world[road_core] = raw[road_core]"]
    D["4x MSAA 4D Vehicles,<br/>Pedestrians & Shadows"] --> I["Porter-Duff OVER<br/>Final 24 FPS Frame"]
    H --> I

    classDef protect fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef neural fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef out fill:#164e63,stroke:#22d3ee,color:#ffffff

    class A,H protect
    class F neural
    class I out
```

---

## Ablation: Sparse SfM vs. Multi-View Verified Depth Anything V2 Seeds

Unconstrained monocular depth back-projection creates severe flying-veil artifacts at sky and occlusion boundaries. Our `v5_00_da2_dense_seeds.py` stage anchors every keyframe's inverse depth against visible COLMAP 3D points (`RANSAC + IRLS`), erodes sky/dynamic/gradient-edge masks, and **accepts a 3D point only if adjacent keyframes agree within `8%` relative metric depth**:

![Animated ablation comparing sparse SfM seeds vs verified Depth Anything V2 dense seeds](docs/media/ablation_sfm_vs_da2.gif)

| Specular Glass Curtain Wall & Foreground Asphalt | Mid-Ground Storefront Corridor Depth |
|:---:|:---:|
| ![Glass facade reconstruction ablation](docs/media/ablation_glass_facade.jpg) | ![Storefront corridor depth ablation](docs/media/ablation_corridor_depth.jpg) |
| *Top-right reflective glass building recovers window mullion structure instead of grey sky smear; bottom-left floating wire artifact disappears.* | *Right-side storefront awning and deep pedestrian corridor behind the red newspaper box resolve cleanly without spiky floaters.* |

---

## Quick Start (Single 12 GB NVIDIA GPU)

### 1. Prerequisites

1. **Python 3.11 / 3.12** with CUDA-enabled PyTorch and dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **External binaries / repos** (placed under `./tools/` or on `PATH`):
   - `ffmpeg` on system `PATH`
   - [Brush](https://github.com/ArthurBrussee/brush) (`./tools/brush/brush_app.exe` or `brush_app`) for masked RGBA SH3 Gaussian training
   - [nv-tlabs/Difix3D](https://github.com/nv-tlabs/Difix3D) cloned into `./tools/Difix3D`
   - *(Optional, auto-cloned by `v5_00`)* [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) in `./tools/Depth-Anything-V2`

### 2. Prepare 4 Surround Clips

Place four time-overlapping dashcam MP4s in `./clips/` sharing a common prefix:
- `<PREFIX>-front.mp4`
- `<PREFIX>-back.mp4`
- `<PREFIX>-left_repeater.mp4`
- `<PREFIX>-right_repeater.mp4`

*(Note: No external `.glb` car mesh is required! If `--glb` is omitted, the renderer automatically synthesizes a sleek, brand-free procedural 3D vehicle proxy. You may optionally supply your own `--glb path/to/vehicle.glb`.)*

### 3. Run the Full 5-Layer Pipeline

```powershell
# Stage 1: 12 FPS 4-cam extraction + SegFormer / YOLO / Optical-Flow dynamic decoupling
python scripts/v4_01_extract_12fps.py `
  --clips-dir ./clips --clip-prefix <PREFIX> `
  --out-dir ./work/scene01 `
  --start 31.0 --duration 29.0 --eval-start 34.0 --eval-end 59.0 --fps 12.0

# Stage 2: 4-camera COLMAP SfM, matched-submodel rig fusion & 24 FPS chase trajectory
python scripts/v4_02_fuse_12fps_rig.py `
  --work-dir ./work/scene01 --clips-dir ./clips `
  --chase-height-m 3.0 --chase-dist-m 9.5 --pitch-down-deg 8.0 --vfov-deg 52.0

# Stage 2.5 (Optional V5.5 Upgrade): Multi-view verified Depth Anything V2 dense seed injection
# Default --encoder vits uses Apache-2.0 weights (vitb / vitl are non-commercial CC-BY-NC-4.0)
python scripts/v5_00_da2_dense_seeds.py `
  --work-dir ./work/scene01 --encoder vits --max-add 260000

# Stage 3A: Three-layer photographic surfaces (3.5 cm/px road & sidewalk atlas + 4 cm/px facades)
python scripts/v4_03_photographic_surfaces.py `
  --work-dir ./work/scene01 --res-m 0.035 --v6-consistency

# Stage 3B: Masked RGBA SH-degree-3 Gaussian training with Brush
./tools/brush/brush_app ./work/scene01/brush_dataset_v4 `
  --total-steps 22000 --max-resolution 1400 --sh-degree 3 `
  --export-path ./work/scene01/splats_v4 --export-name scene.ply --export-every 22000

# Stage 4: 4D ground-constrained vehicle & pedestrian tracking + 1536x864 @ 24 FPS ModernGL render
python scripts/v5_01_track_4d_actors.py --work-dir ./work/scene01
python scripts/v5_02_render_hd24_4d.py --work-dir ./work/scene01

# Stage 5: Road-locked temporal Difix-ref refinement & local Web Viewer export
python scripts/v5_03_difix_and_publish.py `
  --work-dir ./work/scene01 --viewer-dir ./work/scene01/publish

# Launch Interactive Web Viewer (Video Modes + Free-Viewpoint 3DGS Orbit)
python viewer/serve.py `
  --viewer-dir ./work/scene01/publish --data-dir ./work/scene01/publish --port 8090
```

Open `http://127.0.0.1:8090/` in your browser.

---

## Measured Single-GPU Benchmarks (NVIDIA RTX 5070 12 GB, 25s Clip / 1,392 Views)

| Pipeline Stage | Script / Tool | Output / Scale | Wall-Clock Time |
|---|---|---|---|
| **1. Extraction & Dynamic Masking** | `v4_01_extract_12fps.py` | `1,392` RGBA/mask views (`4 × 348`) | `12m 35s` |
| **2. 4-Cam SfM & Rig Fusion** | `v4_02_fuse_12fps_rig.py` | `153,886` SfM anchors + `600` chase poses | `83m 50s` *(~25m on 15s clip)* |
| **2.5 Verified DA2 Dense Seeds** | `v5_00_da2_dense_seeds.py` | `4.57M` raw -> `+260,000` novel 3D seeds | `1m 39s` |
| **3A. Photographic Surfaces (CPU)** | `v4_03_photographic_surfaces.py` | `2114×2771` road/curb atlas + `4` facades | `6m 46s` *(runs parallel to Brush)* |
| **3B. SH3 Gaussian Training (GPU)** | `brush_app` (`22,000` steps) | `1,609,582` SH3 splats (`~6.1 GiB` GPU mem) | `17m 13s` |
| **4. 4D Actor Tracking & HD Render** | `v5_01` + `v5_02` | `24` vehicles, `386` ped tracks, `600` HD frames | `6m 38s` |
| **5. Road-Locked `Difix-ref`** | `v5_03_difix_and_publish.py` | `600` frames @ `1536×864` (`5.71 GiB` PyTorch alloc) | `18m 16s` |

---

## Repository Layout

```text
dashcam-4d-layers/
├── scripts/
│   ├── v4_01_extract_12fps.py          # Stage 1: 12 FPS 4-cam extraction, SegFormer + YOLO + optical flow
│   ├── v4_02_fuse_12fps_rig.py         # Stage 2: Per-cam SfM, matched-submodel rig fusion, curved ground
│   ├── v5_00_da2_dense_seeds.py        # Stage 2.5: Adjacent-view verified Depth Anything V2 seed injection
│   ├── v4_03_photographic_surfaces.py  # Stage 3A: 3.5 cm/px road & raised-sidewalk atlas + RANSAC facades
│   ├── v5_01_track_4d_actors.py        # Stage 4A: 4D ground-ray vehicle proxies & hybrid-lifted pedestrians
│   ├── v5_02_render_hd24_4d.py         # Stage 4B: 1536x864 @ 24 FPS 4x MSAA hardware Z-occluded renderer
│   ├── v5_03_difix_and_publish.py      # Stage 5: Temporal depth-warped Difix-ref + Road-Core pixel lock
│   └── v3_*.py / v4_04_*.py            # Shared geometry, shader,procedural vehicle & temporal-warp helpers
├── viewer/
│   ├── index.html                      # Interactive comparison & WebGL 3DGS Orbit viewer
│   └── serve.py                        # Local COOP/COEP HTTP range-streaming server
├── docs/media/                         # Curated showcase animations & ablation comparisons
├── requirements.txt
└── THIRD_PARTY_NOTICES.md              # MIT code license + upstream model license disclosures
```

---

## Known Limitations

- **Offline reconstruction**: Designed for high-quality offline replay (~45–60 min for a 15s clip, ~2h for a 25s clip on one consumer GPU), not real-time in-car inference.
- **Actor representation**: Moving vehicles are rendered with color- and dimension-matched 3D proxy meshes (not per-instance deformed CAD reconstructions), and pedestrians are rendered as ground-anchored RGBA billboard sprites with hardware depth occlusion.
- **Camera rig priors**: Default lever-arm priors target a standard 4-camera consumer sedan/crossover layout (front windshield, rear tailgate, left/right rear-facing fender cameras) and require forward vehicle motion for initial monocular SfM scale/ground calibration.

---

## License & Disclaimer

- **Source Code**: [MIT License](THIRD_PARTY_NOTICES.md)
- **Third-Party Models & Binaries**: Upstream checkpoints (`Difix-ref`, `SegFormer`, `Ultralytics YOLO`, optional `Depth-Anything-V2-Base`) are downloaded separately at runtime and remain subject to their respective upstream licenses (including non-commercial research restrictions on certain weights). See **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for full details.
- **Independent Project**: Not affiliated with or endorsed by any automaker.
