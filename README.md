![Python](https://img.shields.io/badge/Python-3.11+-blue)
![YOLO](https://img.shields.io/badge/YOLO-v8-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Colab](https://img.shields.io/badge/Colab-L4_GPU-orange)

# 🚁 Aerial Object Detection for Autonomous Systems

Computer Vision pipeline for detecting vehicles and pedestrians from aerial perspectives (UAVs/Drones). Designed around a **two-tier Edge AI architecture**: high-resolution detection for companion computers and an ultra-lightweight **INT8-quantized** model tailored for constrained microcontrollers.

## 🎯 Objective & Architecture Strategy

Standard object detection models struggle on aerial imagery due to the top-down perspective, scale variation, and tiny target footprints. Furthermore, deploying a single heavy model across all hardware tiers is impractical:

* **Tier 1 — Tactical Edge / Companion Computers (`YOLOv8m` @ `1280×1280`):** Maximum recall across all 10 VisDrone classes, including small pedestrians and bicycles. Built for **NVIDIA Jetson Orin Nano**, **Raspberry Pi 5 + Hailo-8L**, or Ground Control Stations (GCS).
* **Tier 2 — Ultra-Edge MCU & CPU (`YOLOv8n INT8` @ `320×320`):** Full integer quantized TFLite model (`~3.2 MB`) engineered to fit within the **16 MB Flash / 8 MB Octal PSRAM** memory budget of an **ESP32-S3 N16R8**, acting as a low-power vehicle detection trigger.

## 🛠 Tech Stack

- **Core:** Python 3.11, Ultralytics YOLOv8, OpenCV
- **Quantization & Runtime:** TensorFlow Lite (Full Integer INT8), XNNPACK CPU Delegate, ONNX / OpenVINO
- **Dataset:** VisDrone2019-DET (10,209 images, 10 classes)
- **Target Hardware:**
  - *Tier 1:* NVIDIA Tesla T4 / Jetson Orin / Raspberry Pi 5
  - *Tier 2:* ESP32-S3 N16R8 (16MB Flash, 8MB PSRAM) & x86/ARM CPUs

## 📊 Benchmarks & Performance

All benchmarks were conducted on the **VisDrone2019-DET** validation set (548 images, 10 classes) at **1280×1280** input resolution — critical for small aerial objects.

### 🎯 Model Architecture
- **Base Architecture:** YOLOv8m (Ultralytics)
- **Training Strategy:** Transfer learning from COCO-pretrained weights
- **Parameters:** 25.9M (fused)
- **GFLOPs:** 78.7
- **Input Resolution:** 1280×1280 (optimized for small aerial objects)
- **Dataset:** VisDrone2019-DET (10,209 images, 10 classes)

> 💡 **Note:** We use the standard YOLOv8m architecture without modifications. 
> The model is fine-tuned on VisDrone to specialize in aerial object detection, 
> achieving **+280% mAP improvement** over COCO-pretrained baseline.

### 🖥️ Test Environment
| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA Tesla T4 (15 GB VRAM) via Google Colab Pro |
| **Runtime** | PyTorch 2.14.1 + CUDA 13.0, Ultralytics 8.4.228 |
| **Batch Size** | 1 (Edge AI inference simulation) |

### 1. Two-Tier Model Comparison (VisDrone2019-DET `val` set)

| Model Variant | Input Size | Precision | Size (MB) | mAP@0.5 | mAP@0.5:0.95 | Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **YOLOv8m** (COCO baseline) | 1280×1280 | FP32 | 49.7 | ~0.150 | ~0.080 | Baseline reference |
| **YOLOv8m** (VisDrone fine-tuned) | 1280×1280 | FP32 | 49.7 | **0.582** | **0.368** | Jetson / RPi AI Kit / GPU |
| **YOLOv8n** (VisDrone fine-tuned) | 320×320 | FP32 | 6.2 | 0.148 | 0.076 | Pre-quantization baseline |
| **YOLOv8n** (VisDrone quantized) | 320×320 | **INT8** | **~3.2** | **0.145** | **0.074** | **ESP32-S3 N16R8** / Edge CPU |
| **YOLOv8m** (VisDrone INT8) | 1280×1280 | INT8 | 25.7 | 0.577 | 0.364 | NPU / Edge AI Accelerators |

> **Quantization Impact:** Converting `YOLOv8n` from FP32 to Full Integer INT8 reduced model size by **~48%** (and **15.5×** compared to `YOLOv8m`) with only a **0.003 (~2%) drop** in `mAP@0.5` (`0.148 → 0.145`).

### 2. Per-Class Accuracy (`YOLOv8m` @ `1280×1280`)

| Class | mAP@0.5 | Class | mAP@0.5 |
| :--- | :---: | :--- | :---: |
| 🚗 `car` | **0.885** | 🚲 `bicycle` | 0.384 |
| 🚌 `bus` | **0.740** | 🛺 `awning-tricycle` | 0.274 |
| 🚶 `pedestrian` | **0.683** | — | — |

### 3. Inference Speed & Real-World Video Test

| Model & Precision | Resolution | Hardware | Latency | FPS | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **YOLOv8m (FP32)** | 1280×1280 | NVIDIA Tesla T4 | 92.4 ms | 10.8 | PyTorch baseline (`batch=1`) |
| **YOLOv8m (FP16)** | 1280×1280 | NVIDIA Tesla T4 (TRT) | ~45.0 ms* | ~22.0* | *Estimated TensorRT benchmark |
| **YOLOv8n (INT8)** | 320×320 | CPU | **28.16 ms** | **35.5** | TFLite XNNPACK (`batch=1`) |

**Field Video Verification (`drone_video.mp4`, 150 frames, daytime urban traffic):**
* **YOLOv8n INT8 (`320×320`):** Sustained **35.5 FPS** on CPU, detecting an average of **27.5 cars/frame** (4,120 total `car` detections + `van`/`bus`).
* **Side-by-Side Comparison (`1280px FP32` vs `320px INT8`):** While `YOLOv8m` at `1280px` reliably resolves pedestrians on crosswalks and separates dense parked vehicles (`0.80–0.91` confidence), `YOLOv8n INT8` at `320px` captures ~90% of moving road vehicles (`0.35–0.77` confidence) while skipping 2–3px pedestrian silhouettes — an expected trade-off for microcontroller deployment.

### 🧠 Edge Deployment Roadmap
| Format | Quantization | Est. Size | Target Platform |
| :--- | :---: | :---: | :--- |
| `.pt` (PyTorch) | FP32 | 49.7 MB | Training / Validation |
| `.onnx` | FP16 | ~50 MB | Jetson Nano / Raspberry Pi 5 + Hailo |
| `.engine` (TensorRT) | FP16 | ~50 MB | Jetson Orin / T4 Server |
| `.tflite` | **INT8** | **~3.2 MB** | **ESP32-S3, Kendryte K210, STM32** |

## 🔄 Tier Comparison (Visual)

### Side-by-Side: YOLOv8m (1280px) vs YOLOv8n INT8 (320px)

![Tier Comparison](assets/comparison.gif)

*Animated comparison showing Tier 1 (left, high-res) vs Tier 2 (right, quantized) on the same aerial footage.*

### Key Frame Analysis

| Aspect | Tier 1: YOLOv8m @ 1280px | Tier 2: YOLOv8n INT8 @ 320px |
| :--- | :---: | :---: |
| **Model Size** | 49.7 MB | **~3.2 MB** (15.5× smaller) |
| **Input Resolution** | 1280×1280 | 320×320 |
| **Pedestrian Recall** | ✅ Excellent (0.68 mAP) | ❌ Lost (2–3px silhouettes) |
| **Vehicle Recall** | ✅ Excellent (0.88 mAP car) | ✅ ~90% of moving cars |
| **Inference (CPU)** | ~11 FPS (T4 GPU) | **35.5 FPS** (CPU) |
| **Target Hardware** | Jetson Orin / RPi 5 + Hailo | **ESP32-S3 N16R8** / Edge CPU |
| **Use Case** | Full situational awareness | Low-power vehicle trigger |

![Comparison Frame](assets/comparison_frame.png)

*Single-frame breakdown: Tier 1 detects pedestrians on crosswalks and separates parked cars; Tier 2 captures moving traffic reliably but misses small static objects.*

## 📸 Detection Examples

### Night urban intersection
![Night Detection](assets/two.png)

### Day city traffic
![Day Detection](assets/one.png)

## 📦 Setup

```bash
git clone https://github.com/kot-edge/aerial-yolo-detection.git
cd aerial-yolo-detection

python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 🏋️ Training

```bash
python src/train.py
# Resume interrupted training:
python src/train.py --resume
```

## 🧪 Inference & Benchmarking

**Run Quantized INT8 Model on Aerial Video**
```bash
python src/test_tflite.py \
  --weights weights/yolov8n_320_int8.tflite \
  --source drone_video.mp4 \
  --imgsz 320 \
  --conf 0.25 \
  --max-frames 150 \
  --save
```

**Run Standard PyTorch / ONNX Inference**
```bash
python src/test.py --source your_drone_video.mp4
```

**Compare Size, Latency, FPS & mAP Across Formats**
```bash
python src/benchmark.py --weights-dir weights --imgsz 320 --skip-val
```

## 🔧 Export for Edge Deployment

```bash
# Full Integer INT8 TFLite (calibrated on VisDrone)
python src/export.py --weights best.pt --format tflite --int8 --imgsz 320

# OpenVINO INT8 / ONNX for x86 & ARM Edge CPUs
python src/export.py --weights best.pt --format openvino --int8 --imgsz 640
```

## 📂 Project Structure

```
aerial-yolo-detection/
├── assets/              # Screenshots & demo media
├── data/
│   └── VisDrone.yaml
├── src/
│   ├── train.py
│   ├── test.py
│   ├── test_tflite.py
│   ├── export.py
│   └── benchmark.py
├── weights/             # Exported models (.pt, .tflite, .onnx, .engine)
├── requirements.txt
├── .gitignore
└── README.md
```

## 🔒 Security & Embedded Considerations

Approaching Edge ML as part of a hardware-security lifecycle:

- **Model Integrity:** Cryptographic signing (SHA-256 / ECDSA) of `.tflite` binaries prior to flashing onto field hardware to prevent weight tampering.
- **Memory Determinism:** Static Tensor Arena sizing for 320×320 INT8 inference (~3.0 MB peak activation buffer) to prevent heap fragmentation or OOM crashes within the 8 MB PSRAM of ESP32-S3.
- **Adversarial Robustness:** Strong geometric and photometric augmentations (HSV shifts, mosaic, mixup) to mitigate physical camouflage and sensor noise.

## 🎥 Demo

| Demo | Description |
|------|-------------|
| [Detection Demo 1](assets/demo2.gif) | Urban traffic from 100m altitude |
| [Detection Demo 2](assets/demo1.gif) | Pedestrian detection in park area |

*For best viewing, download the videos from `assets/` or check the screenshots above.*

## 🧩 Engineering Challenges & Trade-offs

| Challenge | Solution |
|-----------|----------|
| Small objects (10–30 px) in aerial frames | 1280×1280 input resolution + mosaic/copy-paste augmentation for Tier 1 (YOLOv8m). |
| MCU Flash & RAM limits (<8 MB PSRAM) | Switched Tier 2 to YOLOv8n at 320×320 with Full Integer INT8 quantization (~3.2 MB binary). |
| Resolution vs. Class Recall trade-off | Accepted pedestrian recall loss at 320×320 (where people shrink to 2–3 px) in exchange for real-time vehicle detection (27.5 cars/frame). |
| Quantization accuracy degradation | Representative dataset calibration (VisDrone.yaml), keeping mAP@0.5 drop within 2% (0.148 → 0.145). |
| Class imbalance (cars >> pedestrians) | Weighted loss, oversampling rare classes, focal loss variant. |
| Domain gap: COCO → aerial top-down | Progressive fine-tuning: freeze backbone → unfreeze head → full fine-tune. |
| Hidden per-class drop in high-res INT8 (`YOLOv8m @ 1280px`) | While aggregate `mAP@0.5` held steady (`0.582 → 0.577`), per-class analysis revealed `Pedestrian AP` dropped (`0.683 → 0.354`) and CPU latency hit `1368 ms` (`0.7 FPS`) — proving `1280px` requires FP16 GPU/NPU acceleration rather than CPU INT8. |

## 🚀 Roadmap

- [x] Fine-tune YOLOv8m (1280px) and YOLOv8n (320px) on VisDrone2019-DET
- [x] Quantize YOLOv8n to Full Integer INT8 TFLite (~3.2 MB) and benchmark on CPU (35.5 FPS)
- [ ] Flash `yolov8n_320_int8.tflite` onto ESP32-S3 N16R8 via esp-tflite-micro and log on-chip inference latency & PSRAM usage
- [ ] Integrate lightweight multi-object tracking (ByteTrack) for ground station telemetry
- [ ] Experiment with YOLOv10 / RT-DETR for better small-object recall
- [ ] Build a labeled dataset from our own drone flights for domain adaptation
- [ ] Release ONNX + TensorRT pipeline for Jetson Orin / Xavier NX

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 📚 Citation

```bibtex
@inproceedings{zhu2021detection,
  title={Detection and Tracking Meet Drones Challenge},
  author={Zhu, Pengfei and Wen, Longyin and others},
  booktitle={IEEE TPAMI},
  year={2021}
}
```