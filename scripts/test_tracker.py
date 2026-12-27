"""
Script uji Milestone 2: deteksi & tracking Vehicle (yolo11n + ByteTrack) pada VideoSource.

Jalankan dari root project:
    python scripts/test_tracker.py
    python scripts/test_tracker.py --device cpu --imgsz 416
    python scripts/test_tracker.py --max-frames 30 --no-display
"""

import argparse
from pathlib import Path
import sys
import time

import cv2

# Pastikan root project masuk sys.path saat script dijalankan langsung
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_camera_config
from src.tracker import Vehicle, VehicleTracker
from src.video_source import VideoSource

# Warna BGR per kelas Vehicle agar mudah dibedakan secara visual
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (0, 220, 0),
    "motorcycle": (255, 180, 0),
    "bus": (0, 140, 255),
    "truck": (0, 0, 255),
}


def parse_source(value: str | None, default_source: str | int) -> str | int:
    if value is None:
        return default_source
    return int(value) if value.isdigit() else value


def draw_vehicles(frame, vehicles: list[Vehicle]) -> None:
    """Gambar bounding box, track_id, kelas, dan foot_point setiap Vehicle."""
    for v in vehicles:
        x1, y1, x2, y2 = v.bbox
        color = CLASS_COLORS.get(v.class_name, (255, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, v.foot_point, 4, color, -1)

        label = f"#{v.track_id} {v.class_name} {v.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 6), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Uji deteksi & tracking Vehicle (Milestone 2)")
    parser.add_argument("--camera", default="cam-01", help="ID Camera di config/cameras.yaml")
    parser.add_argument("--source", default=None, help="Override sumber video (MP4, RTSP URL, atau 0 untuk webcam)")
    parser.add_argument("--model", default="yolo11n.pt", help="Path/nama model YOLO (.pt atau .onnx)")
    parser.add_argument("--imgsz", type=int, default=None, help="Override resolusi inferensi (default dari YAML)")
    parser.add_argument("--conf", type=float, default=None, help="Override ambang confidence deteksi (default dari YAML)")
    parser.add_argument("--device", default=None, help="Device inferensi (mis. 0, cuda, cpu; default otomatis)")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame yang diproses (0 = tanpa batas)")
    parser.add_argument("--no-display", action="store_true", help="Jalankan tanpa jendela cv2.imshow (mode benchmark/CLI)")
    args = parser.parse_args()

    cam = get_camera_config(args.camera)
    inf_cfg = cam.get("inference", {})
    source = parse_source(args.source, cam["source"])
    target_fps = float(inf_cfg.get("target_fps", 10.0))
    imgsz = args.imgsz if args.imgsz is not None else int(inf_cfg.get("imgsz", 640))
    conf = args.conf if args.conf is not None else float(inf_cfg.get("conf", 0.25))
    loop = bool(cam.get("loop", False))

    print(f"Camera     : {cam['id']} ({cam.get('name', '-')})")
    print(f"Source     : {source}")
    print(f"Model      : {args.model} | imgsz={imgsz} | conf={conf} | device={args.device or 'auto'}")
    print(f"Target FPS : {target_fps}")
    if not args.no_display:
        print("Tekan 'q' di jendela video untuk keluar.")

    tracker = VehicleTracker(
        model_path=args.model,
        imgsz=imgsz,
        conf=conf,
        device=args.device,
    )

    unique_ids: set[int] = set()
    total_infer_ms = 0.0
    shown = 0

    with VideoSource(source=source, target_fps=target_fps, loop=loop) as vs:
        print(f"Stream     : {vs.width}x{vs.height} @ {vs.source_fps:.1f} FPS (stride={vs._compute_frame_stride()})")
        prev_time = time.monotonic()

        for pkt in vs.frames():
            t0 = time.monotonic()
            vehicles = tracker.track(pkt.image)
            infer_ms = (time.monotonic() - t0) * 1000.0
            total_infer_ms += infer_ms

            for v in vehicles:
                unique_ids.add(v.track_id)

            now = time.monotonic()
            loop_fps = 1.0 / max(1e-6, now - prev_time)
            prev_time = now
            shown += 1

            if not args.no_display:
                frame = pkt.image.copy()
                draw_vehicles(frame, vehicles)

                status = (
                    f"{cam['id']} | f={pkt.frame_index} | t={pkt.timestamp_s:.2f}s | "
                    f"vehicles={len(vehicles)} | unique={len(unique_ids)} | "
                    f"infer={infer_ms:.1f}ms | fps={loop_fps:.1f}"
                )
                cv2.putText(frame, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.imshow(f"Traffic Analytics M2 - {cam['id']}", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif shown == 1 or shown % 10 == 0:
                print(
                    f"[frame={pkt.frame_index:4d}] t={pkt.timestamp_s:6.2f}s | "
                    f"vehicles={len(vehicles):2d} | unique={len(unique_ids):3d} | infer={infer_ms:5.1f}ms"
                )

            if args.max_frames > 0 and shown >= args.max_frames:
                break

    if not args.no_display:
        cv2.destroyAllWindows()

    avg_ms = (total_infer_ms / shown) if shown > 0 else 0.0
    print(f"Selesai. Frame={shown} | Unique Vehicle ID={len(unique_ids)} | Rata-rata infer={avg_ms:.1f} ms/frame")


if __name__ == "__main__":
    main()
