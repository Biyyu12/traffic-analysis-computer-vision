"""
Script uji Milestone 1: membuka Camera dari config/cameras.yaml dan menampilkan frame.

Jalankan dari root project:
    python scripts/test_video_source.py
    python scripts/test_video_source.py --camera cam-01 --source 0   # override ke webcam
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
from src.video_source import VideoSource


def parse_source(value: str | None, default_source: str | int) -> str | int:
    if value is None:
        return default_source
    # Jika user mengisi "0", "1", dll. ubah jadi int untuk webcam
    return int(value) if value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Uji pembacaan VideoSource (Milestone 1)")
    parser.add_argument("--camera", default="cam-01", help="ID Camera di config/cameras.yaml")
    parser.add_argument("--source", default=None, help="Override sumber video (MP4 path, RTSP URL, atau 0 untuk webcam)")
    parser.add_argument("--max-frames", type=int, default=0, help="Batas jumlah frame yang dibaca (0 = tanpa batas)")
    args = parser.parse_args()

    cam = get_camera_config(args.camera)
    source = parse_source(args.source, cam["source"])
    target_fps = float(cam.get("inference", {}).get("target_fps", 10.0))
    loop = bool(cam.get("loop", False))

    print(f"Membuka Camera: {cam['id']} ({cam.get('name', '-')})")
    print(f"Source        : {source}")
    print(f"Target FPS    : {target_fps}")
    print("Tekan 'q' di jendela video untuk keluar.")

    with VideoSource(source=source, target_fps=target_fps, loop=loop) as vs:
        print(f"Info Stream   : {vs.width}x{vs.height} @ {vs.source_fps:.1f} FPS (stride={vs._compute_frame_stride()})")

        prev_time = time.monotonic()
        shown = 0

        for pkt in vs.frames():
            now = time.monotonic()
            proc_fps = 1.0 / max(1e-6, now - prev_time)
            prev_time = now

            frame = pkt.image.copy()
            label = f"{cam['id']} | frame={pkt.frame_index} | t={pkt.timestamp_s:.2f}s | loop_fps={proc_fps:.1f}"
            cv2.putText(frame, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.line(frame, (0, 400), (1280, 400), (255, 0, 0), 2)

            cv2.imshow(f"Traffic Analyst - {cam['id']}", frame)
            shown += 1

            if args.max_frames > 0 and shown >= args.max_frames:
                break
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    print(f"Selesai. Total frame diproses: {shown}")


if __name__ == "__main__":
    main()
