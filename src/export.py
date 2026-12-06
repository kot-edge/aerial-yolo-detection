"""
Export trained model to Edge-deployable formats.
Supports TFLite INT8 (for MCU) and ONNX (for CPU inference).
"""
from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/visdrone_aerial/weights/best.pt")
    parser.add_argument("--format", choices=["tflite", "onnx", "openvino"], default="tflite")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 quantization")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.weights)

    export_kwargs = {
        "format": args.format,
        "imgsz": args.imgsz,
        "half": False,
    }

    if args.int8:
        export_kwargs["int8"] = True
        export_kwargs["data"] = "data/VisDrone.yaml"  # needed for calibration

    path = model.export(**export_kwargs)
    print(f"✅ Exported to: {path}")

if __name__ == "__main__":
    main()