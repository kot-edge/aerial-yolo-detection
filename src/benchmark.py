"""
Benchmark script for comparing FP32 (.pt), ONNX, and INT8 (TFLite / OpenVINO) models.
Measures file size (MB), pure inference latency (ms), FPS, and validation mAP.
"""
import argparse
import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO


def get_size_mb(path: Path) -> float:
    """Calculates file or directory size in megabytes."""
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    if path.is_dir():
        total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total_bytes / (1024 * 1024)
    return 0.0


def benchmark_speed(model: YOLO, imgsz: int, runs: int, warmup: int) -> tuple[float, float]:
    """Measures pure forward-pass latency using synthetic frames."""
    dummy_frame = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(warmup):
        model.predict(dummy_frame, imgsz=imgsz, verbose=False)

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(dummy_frame, imgsz=imgsz, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return avg_ms, fps


def benchmark_accuracy(model: YOLO, data_yaml: str, imgsz: int) -> tuple[str, str]:
    """Runs validation to get mAP@0.5 and mAP@0.5:0.95."""
    metrics = model.val(data=data_yaml, imgsz=imgsz, batch=1, verbose=False)
    return f"{metrics.box.map50:.3f}", f"{metrics.box.map:.3f}"


def discover_models(weights_dir: Path) -> list[tuple[str, Path]]:
    """Finds available model artifacts in the weights directory."""
    candidates = [
        ("YOLOv8m (FP32)", weights_dir / "yolov8m_1280_fp32.pt"),
        ("PyTorch (FP32)", weights_dir / "best.pt"),
        ("ONNX (FP32)", weights_dir / "best.onnx"),
        ("OpenVINO (INT8)", weights_dir / "best_int8_openvino_model"),
        ("YOLOv8n TFLite (INT8)", weights_dir / "yolov8n_320_int8.tflite"),
        ("TFLite (INT8 alt)", weights_dir / "best_full_integer_quant.tflite"),
    ]
    found = [(label, path) for label, path in candidates if path.exists()]
    if not found and weights_dir.exists():
        for ext in ("*.pt", "*.onnx", "*.tflite"):
            for p in weights_dir.glob(ext):
                found.append((p.stem, p))
    return found


def main():
    parser = argparse.ArgumentParser(description="Benchmark YOLO model variants")
    parser.add_argument("--weights-dir", default="weights", help="Directory with exported models")
    parser.add_argument("--data", default="data/VisDrone.yaml", help="Path to dataset YAML for mAP evaluation")
    parser.add_argument("--imgsz", type=int, default=320, help="Inference image size (320, 640, or 1280)")
    parser.add_argument("--runs", type=int, default=50, help="Number of timed inference iterations")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup iterations")
    parser.add_argument("--skip-val", action="store_true", help="Skip mAP validation (speed & size only)")
    args = parser.parse_args()

    weights_dir = Path(args.weights_dir)
    models = discover_models(weights_dir)

    if not models:
        print(f"❌ No models found in '{weights_dir}'. Place .pt/.onnx/.tflite weights there first.")
        return

    print(f"🚀 Found {len(models)} model(s). Starting benchmark (imgsz={args.imgsz}, runs={args.runs})...\n")

    results = []
    for label, model_path in models:
        print(f"⏳ Evaluating {label} ({model_path.name})...")
        size_mb = get_size_mb(model_path)
        model = YOLO(str(model_path), task="detect")

        avg_ms, fps = benchmark_speed(model, args.imgsz, args.runs, args.warmup)

        if args.skip_val or not Path(args.data).exists():
            map50, map50_95 = "N/A", "N/A"
        else:
            map50, map50_95 = benchmark_accuracy(model, args.data, args.imgsz)

        results.append({
            "Model": label,
            "Size (MB)": f"{size_mb:.1f}",
            "Latency (ms)": f"{avg_ms:.2f}",
            "FPS": f"{fps:.1f}",
            "mAP@0.5": map50,
            "mAP@0.5:0.95": map50_95,
        })

    print("\n📊 Benchmark Results (Markdown):\n")
    headers = ["Model", "Size (MB)", "Latency (ms)", "FPS", "mAP@0.5", "mAP@0.5:0.95"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in results:
        print("| " + " | ".join(row[h] for h in headers) + " |")


if __name__ == "__main__":
    main()