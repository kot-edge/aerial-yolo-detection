import argparse
import time
from collections import Counter
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Test INT8 TFLite model on aerial video")
    parser.add_argument("--weights", default="weights/yolov8n_320_int8.tflite", help="Path to .tflite model")
    parser.add_argument("--source", default="drone_video.mp4", help="Path to input video")
    parser.add_argument("--imgsz", type=int, default=320, help="Inference resolution (320)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--max-frames", type=int, default=150, help="Limit frames for quick test (0 = all)")
    parser.add_argument("--save", action="store_true", help="Save annotated video to runs/detect/tflite_test")
    args = parser.parse_args()

    print(f"📦 Загружаем модель: {args.weights}")
    model = YOLO(args.weights, task="detect")

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"❌ Не удалось открыть видео: {args.source}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = args.max_frames if args.max_frames > 0 else total_frames
    print(f"🎥 Видео: {args.source} | Всего кадров: {total_frames} | Прогоняем: {limit}\n")

    latencies = []
    class_counts = Counter()
    frame_idx = 0

    # Прогрев первого кадра (TFLite делегат инициализирует буферы)
    ret, first_frame = cap.read()
    if ret:
        model.predict(first_frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while cap.isOpened() and frame_idx < limit:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        results = model.predict(
            frame,
            imgsz=args.imgsz,
            conf=args.conf,
            save=args.save,
            project="runs/detect",
            name="tflite_test",
            exist_ok=True,
            verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for cls_id in boxes.cls.tolist():
                class_counts[model.names[int(cls_id)]] += 1

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"Обработано {frame_idx}/{limit} кадров | Текущий FPS: {1000.0 / dt_ms:.1f}")

    cap.release()

    if not latencies:
        print("❌ Не удалось обработать ни одного кадра.")
        return

    avg_ms = sum(latencies) / len(latencies)
    fps = 1000.0 / avg_ms

    print("\n" + "=" * 45)
    print("📊 ИТОГИ ПРОГОНА INT8 TFLITE:")
    print(f"• Кадров обработано: {frame_idx}")
    print(f"• Средняя задержка:  {avg_ms:.2f} мс / кадр")
    print(f"• Средний FPS (CPU): {fps:.1f} FPS")
    print("• Найденные объекты (суммарно по кадрам):")
    for cls_name, count in class_counts.most_common():
        print(f"   - {cls_name}: {count} (в среднем {count / frame_idx:.1f} на кадр)")
    print("=" * 45)


if __name__ == "__main__":
    main()