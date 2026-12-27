"""
Script uji Milestone 3: VideoSource + VehicleTracker + TrafficAnalytics + Evidence Snapshot.

Jalankan dari root project:
    python scripts/test_analytics.py
    python scripts/test_analytics.py --max-frames 60 --no-display
    python scripts/test_analytics.py --save-snapshots
"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import TrafficAnalytics
from src.config import get_camera_config
from src.snapshot import save_evidence_snapshot
from src.tracker import Vehicle, VehicleTracker
from src.video_source import VideoSource

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (0, 220, 0),
    "motorcycle": (255, 180, 0),
    "bus": (0, 140, 255),
    "truck": (200, 100, 255),
}


def parse_source(value: str | None, default_source: str | int) -> str | int:
    if value is None:
        return default_source
    return int(value) if value.isdigit() else value


def draw_overlay(frame: np.ndarray, analytics: TrafficAnalytics, vehicles: list[Vehicle]) -> None:
    # Gambar poligon jalur (lanes) agar mudah disesuaikan di config/cameras.yaml
    for lane in analytics.lanes:
        poly = lane.polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [poly], isClosed=True, color=(255, 0, 255), thickness=2)
        anchor = lane.polygon[0].astype(np.int32)
        cv2.putText(
            frame,
            f"{lane.name} dir=({lane.allowed_dir[0]:.0f},{lane.allowed_dir[1]:.0f})",
            (int(anchor[0]) + 8, max(int(anchor[1]) + 22, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 255),
            2,
        )

    # Gambar area Calibration (trapesium kuning tipis)
    pts = analytics.calibration.image_points.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

    # Gambar Counting Line (biru terang)
    cv2.line(frame, analytics.line_start, analytics.line_end, (255, 200, 0), 3)

    # Gambar setiap Vehicle beserta estimasi kecepatan
    for v in vehicles:
        x1, y1, x2, y2 = v.bbox
        speed = analytics.get_speed_kmh(v.track_id)
        wrong_way = analytics.is_wrong_way(v.track_id)
        overspeed = speed > analytics.speed_limit_kmh

        color = (0, 0, 255) if (wrong_way or overspeed) else CLASS_COLORS.get(v.class_name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, v.foot_point, 4, color, -1)

        flags = []
        if overspeed:
            flags.append("OVERSPEED")
        if wrong_way:
            flags.append("WRONG-WAY")
        suffix = f" [{' '.join(flags)}]" if flags else ""
        label = f"#{v.track_id} {v.class_name} {speed:.0f}km/h{suffix}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 6), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    # Bar status ringkas
    v_over = analytics.violations_by_type.get("overspeed", 0)
    v_wrong = analytics.violations_by_type.get("wrong_way", 0)
    status = (
        f"{analytics.camera_id} | Passages={analytics.total_passages} "
        f"| Overspeed={v_over} | Wrong-Way={v_wrong} | Limit={analytics.speed_limit_kmh:.0f}km/h"
    )
    cv2.putText(frame, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Uji analitik inti lalu lintas (Milestone 3)")
    parser.add_argument("--camera", default="cam-01", help="ID Camera di config/cameras.yaml")
    parser.add_argument("--source", default=None, help="Override sumber video")
    parser.add_argument("--model", default="yolo11n.pt", help="Path/nama model YOLO")
    parser.add_argument("--imgsz", type=int, default=None, help="Override resolusi inferensi (default dari YAML)")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence deteksi (default dari YAML)")
    parser.add_argument("--device", default=None, help="Device inferensi (mis. 0, cuda, cpu)")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame (0 = tanpa batas)")
    parser.add_argument("--no-display", action="store_true", help="Jalankan tanpa jendela cv2.imshow")
    parser.add_argument("--save-snapshots", action="store_true", help="Simpan Evidence Snapshot JPEG saat Violation terjadi")
    args = parser.parse_args()

    cam = get_camera_config(args.camera)
    inf_cfg = cam.get("inference", {})
    source = parse_source(args.source, cam["source"])
    target_fps = float(inf_cfg.get("target_fps", 10.0))
    imgsz = args.imgsz if args.imgsz is not None else int(inf_cfg.get("imgsz", 640))
    conf = args.conf if args.conf is not None else float(inf_cfg.get("conf", 0.25))
    loop = False if args.no_display else bool(cam.get("loop", False))

    print(f"Camera     : {cam['id']} ({cam.get('name', '-')})")
    print(f"Source     : {source}")
    print(f"Inference  : model={args.model} | imgsz={imgsz} | conf={conf} | target_fps={target_fps}")
    print(f"Rules      : speed_limit={cam.get('speed_limit_kmh', 50)} km/h | allowed_dir={cam.get('allowed_direction', [0, 1])}")
    print(f"Snapshots  : {'ON (snapshots/)' if args.save_snapshots else 'OFF'}")

    tracker = VehicleTracker(model_path=args.model, imgsz=imgsz, conf=conf, device=args.device)
    analytics = TrafficAnalytics.from_camera_config(cam)

    saved_snapshots = 0
    processed = 0

    with VideoSource(source=source, target_fps=target_fps, loop=loop) as vs:
        for pkt in vs.frames():
            vehicles = tracker.track(pkt.image)
            new_passages, new_violations = analytics.update(vehicles, pkt.timestamp_s)

            for p in new_passages:
                print(
                    f"[PASSAGE]   t={p.timestamp_s:6.2f}s | #{p.track_id} {p.class_name:10s} | "
                    f"dir={p.direction:9s} | speed={p.speed_kmh:5.1f} km/h"
                )

            for viol in new_violations:
                snap_info = ""
                if args.save_snapshots:
                    snap_path = save_evidence_snapshot(pkt.image, viol)
                    saved_snapshots += 1
                    snap_info = f" | snapshot={snap_path}"
                print(
                    f"[VIOLATION] t={viol.timestamp_s:6.2f}s | {viol.violation_type.upper():9s} | "
                    f"#{viol.track_id} {viol.class_name:10s} | speed={viol.speed_kmh:5.1f} km/h{snap_info}"
                )

            processed += 1

            if not args.no_display:
                frame = pkt.image.copy()
                draw_overlay(frame, analytics, vehicles)
                cv2.imshow(f"Traffic Analytics M3 - {cam['id']}", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames > 0 and processed >= args.max_frames:
                break

    if not args.no_display:
        cv2.destroyAllWindows()

    print("\n--- Ringkasan Milestone 3 ---")
    print(f"Frame diproses    : {processed}")
    print(f"Total Passage     : {analytics.total_passages} {analytics.passages_by_class}")
    print(f"Total Violation   : {analytics.violations_by_type}")
    if args.save_snapshots:
        print(f"Snapshot tersimpan: {saved_snapshots}")


if __name__ == "__main__":
    main()
