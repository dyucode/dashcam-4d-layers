# License & Third-Party Notices

## Project Source Code License (MIT)

The original Python orchestration, geometry calibration, photographic atlas projection, 4D ground-ray actor tracking, procedural vehicle proxy, OpenGL shaders, and web viewer source code in this repository are released under the **MIT License**:

```text
MIT License

Copyright (c) 2026 Dashcam 4D Layers Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Independent Research Disclaimer

**Dashcam 4D Layers** is an independent computer-vision and computer-graphics research project for generic multi-camera consumer dashcam footage. It is **not** affiliated with, endorsed by, sponsored by, or derived from any automotive manufacturer or proprietary driver-assistance system. No proprietary vehicle 3D CAD/GLB meshes or pretrained weights are distributed in this repository.

---

## Third-Party Models & External Tools (Downloaded Separately at Runtime)

This repository contains **source code only** and does not redistribute third-party model weights or external binaries. When you run the pipeline, external tools and Hugging Face checkpoints are fetched directly from their official upstream authors under their respective licenses:

| Component | Upstream Source | Upstream License / Terms | Notes |
|---|---|---|---|
| **COLMAP / pycolmap** | [colmap/colmap](https://github.com/colmap/colmap) | BSD-3-Clause (core) | Structure-from-Motion & bundle adjustment |
| **Brush 3DGS Trainer** | [ArthurBrussee/brush](https://github.com/ArthurBrussee/brush) | Apache-2.0 | External Vulkan/WebGPU 3D Gaussian Splatting binary |
| **Depth Anything V2 (`vits`)** | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | **Apache-2.0** (Small `vits`, default) | Optional `vitb` / `vitl` weights are **CC-BY-NC-4.0** (non-commercial) |
| **Difix3D / `nvidia/difix_ref`** | [nv-tlabs/Difix3D](https://github.com/nv-tlabs/Difix3D) | **NVIDIA Source Code / Model License** | Non-commercial research terms apply to `nvidia/difix_ref` weights |
| **SegFormer-B2 Cityscapes** | [nvidia/segformer-b2-finetuned-cityscapes-1024-1024](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024) | NVIDIA SegFormer License | Semantic sky / road / sidewalk / building segmentation |
| **Ultralytics YOLO** | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 (or Enterprise License) | Instance segmentation for dynamic vehicle & pedestrian masks |

> **Commercial-Use Notice:** Although the Python scripts in this repository are MIT-licensed, running the full default pipeline invokes upstream checkpoints (`nvidia/difix_ref`, `SegFormer`, `Ultralytics`, or optional `Depth-Anything-V2-Base`) that carry non-commercial or copyleft terms. Review and comply with each upstream license for your intended use case.
