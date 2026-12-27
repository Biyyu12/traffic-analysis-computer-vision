"""
Penyimpanan Evidence Snapshot (JPEG) saat Violation pertama kali terdeteksi.

Mengikuti istilah domain di GLOSSARY.md: Evidence Snapshot.
"""

from pathlib import Path

import cv2
import numpy as np

from src.analytics import Violation


def save_evidence_snapshot(
    frame: np.ndarray,
    violation: Violation,
    output_dir: str | Path = "snapshots",
) -> Path:
    """Gambar anotasi pelanggaran pada salinan frame dan simpan sebagai file JPEG."""
    out_dir = Path(output_dir) / violation.camera_id
    out_dir.mkdir(parents=True, exist_ok=True)

    annotated = frame.copy()
    x1, y1, x2, y2 = violation.bbox
    color = (0, 0, 255)  # Merah untuk Violation

    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

    label = f"{violation.violation_type.upper()} | #{violation.track_id} {violation.class_name}"
    if violation.violation_type == "overspeed":
        label += f" | {violation.speed_kmh:.1f} km/h (limit {violation.speed_limit_kmh:.0f})"

    meta = f"cam={violation.camera_id} | t={violation.timestamp_s:.2f}s"
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    (mw, mh), _ = cv2.getTextSize(meta, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    box_w = max(lw, mw) + 24
    box_h = lh + mh + 34

    # Latar belakang gelap agar teks tetap terbaca di atas langit terang
    cv2.rectangle(annotated, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
    cv2.putText(annotated, label, (16, 16 + lh), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(annotated, meta, (16, 26 + lh + mh), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    filename = f"{violation.violation_type}_id{violation.track_id}_t{violation.timestamp_s:.2f}s.jpg"
    path = out_dir / filename
    cv2.imwrite(str(path), annotated)
    return path
