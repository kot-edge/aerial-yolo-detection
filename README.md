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

## 📊 Results
- **Architecture:** YOLOv8m (39M parameters)
- **Input Resolution:** 1280×1280 (critical for small aerial objects)
- **mAP@0.5:** ~0.55 (vs ~0.15 for base COCO weights)
- **Confidence:** 80-90% on vehicles, 40-60% on pedestrians
- **Optimization:** Ready for INT8 quantization (TFLite) to run on microcontrollers

## 📊 Benchmarks

| Model | mAP@0.5 | mAP@0.5:0.95 | FPS (L4 GPU) | FPS (CPU) |
|-------|---------|--------------|--------------|-----------|
| YOLOv8m (COCO) | 0.15 | 0.08 | 45 | 5 |
| **YOLOv8m (VisDrone, ours)** | **0.55** | **0.32** | **42** | **4** |
| YOLOv8m (VisDrone, INT8) | 0.53 | 0.30 | - | 12 |

*(Metrics obtained via `model.val()` and timed `model.predict()` on L4 GPU / CPU)*

## 📸 Detection Examples

### Night urban intersection
![Night Detection](assets/one.png)

### Day city traffic
![Day Detection](assets/two.png)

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
| [Detection Demo 1](assets/demo1.mp4) | Pedestrian detection in park area |
| [Detection Demo 2](assets/demo2.mp4) | Urban traffic from 100m altitude | Urban traffic from 100m altitude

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
