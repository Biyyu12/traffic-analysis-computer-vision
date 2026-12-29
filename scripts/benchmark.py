"""
Benchmark kecepatan inferensi & tracking (FPS, latensi ms/frame, rata-rata deteksi).

Membandingkan model PyTorch (.pt) vs ONNX (.onnx) pada berbagai imgsz dan device.

Jalankan dari root project:
    python scripts/benchmark.py --model yolo11n.pt --imgsz 640 --frames 60
    python scripts/benchmark.py --model yolo11n.onnx --imgsz 640 --device cpu --frames 60
"""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tracker import VehicleTracker
from src.video_source import VideoSource


def run_benchmark(
    model_path: str,
    source: str,
    imgsz: int,
    conf: float,
    target_fps: float,
    device: str | None,
    max_frames: int,
) -> None:
    tracker = VehicleTracker(model_path=model_path, imgsz=imgsz, conf=conf, device=device)

    latencies_ms: list[float] = []
    total_vehicles = 0

    with VideoSource(source=source, target_fps=target_fps, loop=False) as vs:
        for i, pkt in enumerate(vs.frames()):
            if i >= max_frames:
                break
            t0 = time.perf_counter()
            vehicles = tracker.track(pkt.image)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Lewati frame pertama sebagai warmup agar angka lebih stabil
            if i == 0:
                continue
            latencies_ms.append(dt_ms)
            total_vehicles += len(vehicles)

    if not latencies_ms:
        print("Tidak ada cukup frame untuk benchmark.")
        return

    avg_ms = sum(latencies_ms) / len(latencies_ms)
    min_ms = min(latencies_ms)
    max_ms = max(latencies_ms)
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    avg_det = total_vehicles / len(latencies_ms)

    print(
        f"model={model_path} | imgsz={imgsz} | device={device or 'auto'} "
        f"| frames={len(latencies_ms)} | avg={avg_ms:.1f}ms (min={min_ms:.1f}, max={max_ms:.1f}) "
        f"| fps={fps:.1f} | avg_det={avg_det:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pipeline deteksi + tracking (Milestone 6)")
    parser.add_argument("--model", default="yolo11n.pt", help="Path model (.pt atau .onnx)")
    parser.add_argument("--source", default="data/sample.mp4", help="Sumber video benchmark")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolusi inferensi")
    parser.add_argument("--conf", type=float, default=0.51, help="Confidence threshold")
    parser.add_argument("--target-fps", type=float, default=10.0, help="Target FPS frame skipping")
    parser.add_argument("--device", default=None, help="Device inferensi (cpu, cuda, 0)")
    parser.add_argument("--frames", type=int, default=60, help="Jumlah frame yang diuji")
    args = parser.parse_args()

    run_benchmark(
        model_path=args.model,
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        target_fps=args.target_fps,
        device=args.device,
        max_frames=args.frames,
    )


if __name__ == "__main__":
    main()
