![Python](https://img.shields.io/badge/Python-3.10+-blue)
![YOLO](https://img.shields.io/badge/YOLO-v8-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Colab](https://img.shields.io/badge/Colab-L4_GPU-orange)

# 🚁 Aerial Object Detection for Autonomous Systems

Computer Vision pipeline for detecting vehicles and pedestrians from aerial perspectives (UAVs/Drones). Designed with Edge deployment and Security in mind.

## 🎯 Objective
Standard object detection models fail on aerial imagery due to the top-down perspective and small object sizes. This project fine-tunes YOLOv8 on the VisDrone dataset to achieve real-time detection for autonomous navigation and situational awareness.

## 🛠 Tech Stack
- **Core:** Python 3.10+, Ultralytics YOLOv8
- **Hardware Acceleration:** Google Colab Pro (NVIDIA L4 GPU)
- **Dataset:** VisDrone (10,209 images, 10 classes)
- **Target Hardware:** Edge AI (ESP32-S3, Kendryte K210, STM32)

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

### 🎯 Accuracy Metrics (VisDrone val)
| Model | Params | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YOLOv8m (COCO-pretrained) | 25.9M | ~0.15 | ~0.08 | — | — |
| **YOLOv8m (Ours, VisDrone)** | **25.9M** | **0.582** | **0.368** | **0.662** | **0.567** |

#### Per-Class mAP@0.5 (Top / Bottom)
| Class | mAP@0.5 | Class | mAP@0.5 |
| :--- | :---: | :--- | :---: |
| 🚗 car | **0.885** | 🚲 bicycle | 0.384 |
| 🚌 bus | 0.740 | 🛺 awning-tricycle | 0.274 |
| 🚶 pedestrian | 0.683 | | |

### ⚡ Inference Speed (End-to-End, batch=1)
| Precision | Latency | FPS | VRAM | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **FP32 (PyTorch)** | 92.4 ms | 10.8 | 676 MB | Baseline |
| **FP16 (PyTorch)** | 93.2 ms | 10.7 | 676 MB | No gain w/o TensorRT |
| **FP16 (TensorRT)** | ~45 ms* | ~22* | ~400 MB* | Estimated for T4 |
| **INT8 (TFLite)** | — | — | — | Target: ESP32-S3 / K210 |

> *\*TensorRT estimates based on YOLOv8m T4 benchmarks from Ultralytics docs. Actual measurements pending.*

### 🧠 Edge Deployment Roadmap
| Format | Quantization | Est. Size | Target Platform |
| :--- | :---: | :---: | :--- |
| `.pt` (PyTorch) | FP32 | 49.7 MB | Training / Validation |
| `.onnx` | FP16 | ~50 MB | Jetson Nano / Raspberry Pi 5 + Hailo |
| `.engine` (TensorRT) | FP16 | ~50 MB | Jetson Orin / T4 Server |
| `.tflite` | **INT8** | **~13 MB** | **ESP32-S3, Kendryte K210, STM32** |

## 📸 Detection Examples

### Night urban intersection
![Night Detection](assets/two.png)

### Day city traffic
![Day Detection](assets/one.png)

## 📦 Setup

```bash
git clone https://github.com/kot-edge/aerial-yolo-detection.git
cd aerial-yolo-detection
pip install -r requirements.txt
```

## 🏋️ Training

```bash
python src/train.py
# Resume interrupted training:
python src/train.py --resume
```

## 🧪 Inference

```bash
python src/test.py --source your_drone_video.mp4
```

## 🔧 Export for Edge Deployment

```bash
# INT8 quantization for microcontrollers
python src/export.py --format tflite --int8
# ONNX for CPU inference
python src/export.py --format onnx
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
│   └── export.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🔒 Security & Embedded Considerations

With a background in Cybersecurity and Computer Engineering, I approach ML not just as a software task, but as part of a hardware-security lifecycle:

- **Model Integrity:** Weights should be cryptographically signed before flashing to Edge devices to prevent tampering.
- **Adversarial Robustness:** Physical adversarial patches (e.g., stickers on vehicles) are a real threat in defense applications — robust augmentation is mandatory.
- **Resource Constraints:** Optimized inference (`stream=True`, tuned NMS) to prevent RAM exhaustion on low-power MCUs.
- **INT8 Quantization:** Reduces model size by ~4x and enables deployment on devices without GPU.

## 🎥 Demo

| Demo | Description |
|------|-------------|
| [Detection Demo 1](assets/demo1.mp4) | Urban traffic from 100m altitude |
| [Detection Demo 2](assets/demo2.mp4) | Pedestrian detection in park area |

*For best viewing, download the videos from `assets/` or check the screenshots above.*

## 🧩 Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| Small objects (10-30px) in 1280px images | Increased input resolution to 1280×1280, mosaic + mixup augmentation |
| Class imbalance (cars >> pedestrians) | Weighted loss, oversampling rare classes, focal loss variant |
| Domain gap: COCO → aerial top-down | Progressive fine-tuning: freeze backbone → unfreeze head → full fine-tune |
| Edge deployment (no GPU, <2MB RAM) | INT8 TFLite quantization, fused NMS, operator fusion |
| Overfitting on limited VisDrone data | Strong augmentations (HSV, flip, copy-paste), label smoothing, early stopping |

## 🚀 Next Steps

- [ ] Deploy quantized model on ESP32-S3 / Kendryte K210 with benchmarking
- [ ] Add multi-object tracking (ByteTrack / BoT-SORT) for temporal consistency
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
