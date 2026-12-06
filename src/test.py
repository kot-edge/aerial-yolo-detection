"""
Inference script for testing the trained model on drone footage.
Includes stream processing and NMS tuning to reduce duplicates.
"""
from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="test_video.mp4", help="Video file, image folder, or camera index")
    parser.add_argument("--weights", default="runs/visdrone_aerial/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    model = YOLO(args.weights)

    results = model.predict(
        source=args.source,
        stream=True,
        save=True,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        verbose=False
    )

    print("Inference completed. Check ./runs/detect/ for results.")

if __name__ == "__main__":
    main()