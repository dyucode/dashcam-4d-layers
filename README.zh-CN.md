# Dashcam 4D Layers（四路行车记录仪 4D 分层世界重建）

### 四路行车记录仪，一个从未拍摄过的视角。

将普通四路环视行车记录仪录制的 `.mp4` 视频（前视、后视、左翼子板、右翼子板），在**无激光雷达（LiDAR）、无 CAN 总线车速、无 IMU/GPS 遥测**的纯视觉条件下，仅用**单张 12 GB 消费级显卡**离线重建为类似车载 3D *Reality View* 环视空间可视化的高空第三人称动态 4D 街景世界（独立开源视觉研究项目）。

[English README](README.md) · [许可证与第三方模型声明](THIRD_PARTY_NOTICES.md)

![三路行车记录仪同步实拍对比高空 4D 重建视角](docs/media/hero_3cam_to_4d.gif)

---

## 为什么值得用「五层混合架构」而不是裸跑 3DGS？

行车记录仪的物理安装高度通常只有 **1.0–1.4 米**。一旦把虚拟摄像机抬升到 **车后 9.5 米、高空 3.0 米** 的俯视追车机位，单一静态 3D Gaussian Splatting 会同时爆发四大死穴：**路面斜向拉伸、动态车流鬼影、反光玻璃幕墙被天空吞噬、以及生成式修补导致的地面标线闪烁**。

`Dashcam 4D Layers` 将整个三维世界拆解为各司其职的 **5 个物理与神经渲染层**：

![五层逐层点亮拆解动图](docs/media/layers_breakdown.gif)

```mermaid
flowchart TD
    A["4 路异步环视行车记录仪 MP4<br/>(前 · 后 · 左翼子板 · 右翼子板)"] --> B["12 FPS 抽帧与容器时间戳诊断<br/>(v4_01_extract_12fps.py)"]
    B --> C["语义 + 实例 + 光流动静解耦<br/>(SegFormer-B2 + YOLO + Lucas-Kanade 光流)"]
    C --> D["四通道可见性掩码<br/>(天空透明 · 自车遮挡 · 动态忽略 · 停放静态车)"]

    subgraph GEO["L1 · 四摄刚性标定与曲面地面几何"]
        E["分相机时序 COLMAP SfM"] --> F["跨子模型一致性筛选与刚性外参融合<br/>(自动修正子模型内参/外参串台)"]
        F --> G["曲面道路高程剖面 z_road(s, l)<br/>与物理轮胎接地点米制尺度标定"]
        G --> H["地面标线高通 NCC 对齐验收<br/>与 24 FPS 高空追车轨迹生成"]
    end

    D --> E

    subgraph GS["L2 · 静态 SH3 高斯环境层"]
        J["COLMAP 稀疏三维锚点 (15.4 万点)"] -.-> K["可选 V5.5: Depth Anything V2<br/>RANSAC + IRLS 米制逆深度对齐"]
        K --> L["相邻关键帧多视角深度一致性校验<br/>(相对误差 <= 8% + 深度断层边缘剔除)"]
        L --> M["0.12 m 体素去重与空白区种子注入<br/>(+26 万新表面点 -> 共 41.4 万种子)"]
        J --> N["Brush 三阶球谐 (SH3) 高斯训练<br/>(RGBA 天空透明约束 + 动态掩码忽略)"]
        M --> N
        N --> O["纯净静态街景高斯模型 (scene.ply)"]
    end

    subgraph PHOTO["L3 · 三层照片级正射与立面贴图"]
        P["多视角光度一致性投影"] --> Q["严选沥青路面正射贴图 (3.5 cm/px)"]
        P --> R["+15 cm 抬升路缘与人行道贴图 (3.5 cm/px)"]
        P --> S["RANSAC 垂直建筑照片立面 (4.0 cm/px)"]
    end

    subgraph ACT["L4 · 地面约束 4D 动态交通参与者"]
        T["四摄实例掩码与去阴影车身反照率采样"] --> U["曲面地面射线求交 + 行人混合高度三维反投影"]
        U --> V["跨相机时空轨迹关联 (24 FPS 车辆代理 + 行人精灵)"]
    end

    H --> J
    H --> P
    H --> T
    D --> T

    subgraph COMP["L5 · 硬件深度遮挡渲染与锁路时序精修"]
        X["ModernGL 分层世界渲染<br/>(天空穹顶 + 曲面照片地面 + 高大遮挡物深度图)"] --> Y["4x MSAA 三维车辆、接触阴影与 4D 行人<br/>(与 3DGS 行道树/灯杆做硬件 Z 深度遮挡)"]
        X --> Z["融合场景深度时序重投影 + 最近真实前视参考帧"]
        Z --> AA["单步 FP16 Difix-ref 精修<br/>(单路 VAE 解码显存优化 · < 6 GiB 显存)"]
        AA --> AB["置信度融合 + 高置信路面像素 100% 锁定<br/>+ 预乘 Alpha 动态演员合成"]
        Y --> AB
    end

    O --> X
    Q --> X
    R --> X
    S --> X
    V --> Y

    AB --> AC["1536x864 @ 24 FPS 高清追车成片"]
    AB --> AD["三摄原画 vs 4D 世界同步对比视频"]
    O --> AE["交互式网页播放器 + 3D 自由旋转 Orbit"]
```

---

## 核心效果展示

| 90° 街角右转立体视差 | 4D 行人行道树遮挡 + 地面文字零漂移锁定 |
|:---:|:---:|
| ![路口 90 度右转](docs/media/turn_90deg_landmark.gif) | ![4D 行人与棕榈树遮挡](docs/media/street_4d_actors_palms.gif) |

### V5.5 消融对比：稀疏 SfM 种子 vs 多视角校验 `Depth Anything V2` 稠密种子

直接反投影单目深度会在天空和物体边缘产生严重的“浮空纱幕伪影”。`v5_00_da2_dense_seeds.py` 利用可见 COLMAP 锚点做逐帧鲁棒逆深度拟合，并在相邻关键帧间强制执行 `<= 8%` 相对深度一致性检验，专门填补反光玻璃幕墙与中远景商铺走廊的几何空白：

![稀疏 SfM vs Depth Anything V2 稠密种子消融动图](docs/media/ablation_sfm_vs_da2.gif)

| 反光玻璃幕墙结构恢复 & 近景路面浮空杂线消除 | 中远景街道商铺纵深打通 |
|:---:|:---:|
| ![玻璃幕墙消融对比](docs/media/ablation_glass_facade.jpg) | ![商铺走廊纵深对比](docs/media/ablation_corridor_depth.jpg) |

---

## 快速复现指南（单张 12 GB NVIDIA 显卡）

1. **安装 Python 依赖**（建议使用 Python 3.11 / 3.12）：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **准备外部工具**（放入 `./tools/`）：
   - 系统 `PATH` 中包含 `ffmpeg`
   - [Brush](https://github.com/ArthurBrussee/brush) 放入 `./tools/brush/brush_app.exe`
   - [nv-tlabs/Difix3D](https://github.com/nv-tlabs/Difix3D) 克隆至 `./tools/Difix3D`
   - **无需准备任何外部 `.glb` 车模文件**：不传 `--glb` 时渲染器会自动生成无品牌程序化 3D 车辆网格；你也可以通过 `--glb` 传入自己拥有使用权的通用车模。
3. **按顺序运行 5 步管线**：完整命令见 [英文主页 Quick Start](README.md#3-run-the-full-5-layer-pipeline)。

---

## 免责声明与开源协议

- **代码协议**：本仓库原创代码采用 **MIT License**。
- **第三方模型权重**：运行时自动下载的上游权重（如 `Difix-ref`、`SegFormer`、`Ultralytics YOLO`、以及可选的 `Depth-Anything-V2-Base`）受各自上游许可证约束（部分权重仅限非商业研究使用），详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **独立研究声明**：本项目为通用多路行车记录仪计算机视觉研究，与任何汽车厂商或专有辅助驾驶产品无关，亦不分发任何第三方品牌车型三维资产。
