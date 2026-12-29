"""
Ekspor model YOLO (.pt) ke format ONNX untuk inferensi ringan di perangkat edge.

Jalankan dari root project:
    python scripts/export_onnx.py
    python scripts/export_onnx.py --model yolo11n.pt --imgsz 640
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Ekspor model YOLO ke ONNX (Milestone 6)")
    parser.add_argument("--model", default="yolo11n.pt", help="Path model PyTorch (.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolusi input statis model ONNX")
    parser.add_argument("--opset", type=int, default=12, help="Versi ONNX opset")
    parser.add_argument("--no-simplify", action="store_true", help="Lewati penyederhanaan graph ONNX")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

    print(f"Mengekspor {model_path} -> ONNX (imgsz={args.imgsz}, opset={args.opset})...")
    model = YOLO(str(model_path))
    out_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
    )
    out_file = Path(str(out_path))
    size_mb = out_file.stat().st_size / (1024 * 1024) if out_file.exists() else 0.0
    print(f"Selesai: {out_file} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
