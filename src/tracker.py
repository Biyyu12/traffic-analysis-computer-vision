"""
Abstraksi deteksi & tracking Vehicle menggunakan YOLO11n + ByteTrack.

Backend ini dirancang terpisah dari logika analitik agar nanti di Milestone 6
mudah diganti/diekspor ke ONNX Runtime untuk perangkat edge.
"""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

# Mapping COCO class ID ke 4 kelas Vehicle yang didukung (lihat GLOSSARY.md)
VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class Vehicle:
    """Satu Vehicle hasil deteksi dan tracking pada satu frame."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)

    @property
    def center(self) -> tuple[int, int]:
        """Titik tengah bounding box (piksel)."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def foot_point(self) -> tuple[int, int]:
        """Titik tengah-bawah bbox (proyeksi ke permukaan jalan untuk Calibration & Counting Line)."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)


class VehicleTracker:
    """
    Wrapper ringan di atas Ultralytics YOLO + ByteTrack untuk melacak Vehicle.

    Args:
        model_path: Path/nama model (.pt sekarang, atau .onnx nanti di Milestone 6).
        imgsz: Resolusi inferensi (mis. 640, 416, atau 320 untuk perangkat edge).
        conf: Ambang minimum confidence deteksi.
        device: Perangkat inferensi ("0" / "cuda" untuk GPU, "cpu" untuk CPU, atau None=otomatis).
        tracker_cfg: File konfigurasi tracker bawaan Ultralytics (default: bytetrack.yaml).
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        imgsz: int = 640,
        conf: float = 0.25,
        device: str | None = None,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.tracker_cfg = tracker_cfg
        self._class_ids = list(VEHICLE_CLASSES.keys())
        self._model = YOLO(model_path)

    def track(self, frame: np.ndarray) -> list[Vehicle]:
        """Jalankan deteksi + ByteTrack pada satu frame dan kembalikan daftar Vehicle."""
        results = self._model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_cfg,
            classes=self._class_ids,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().numpy()
        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        vehicles: list[Vehicle] = []
        for coords, track_id, class_id, conf in zip(xyxy_list, track_ids, class_ids, confidences):
            class_name = VEHICLE_CLASSES.get(class_id)
            if class_name is None:
                continue

            x1, y1, x2, y2 = (int(v) for v in coords)
            vehicles.append(
                Vehicle(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                )
            )

        return vehicles
