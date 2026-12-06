"""
Training script for Aerial Object Detection using YOLOv8.
Dataset: VisDrone (Aerial imagery)
Target: Deployable on Edge devices (ESP32/STM32) with INT8 quantization.
"""
from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    # Load base model or resume
    if args.resume:
        model = YOLO("runs/visdrone_aerial/weights/last.pt")
        print("Resuming from last.pt")
    else:
        model = YOLO("yolov8m.pt")

    results = model.train(
        data="data/VisDrone.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=15,
        name="visdrone_aerial",
        project="./runs",
        save=True,
        plots=True,
        resume=args.resume
    )
    print("Training completed! Check ./runs/visdrone_aerial for metrics.")

if __name__ == "__main__":
    main()