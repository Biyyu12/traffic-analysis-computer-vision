"""
Kalibrasi homografi 4 titik untuk memetakan koordinat piksel ke meter dunia nyata.

Mengikuti istilah domain di GLOSSARY.md: Calibration.
"""

from typing import Any

import cv2
import numpy as np


class Calibration:
    """
    Memetakan titik di gambar (piksel) ke koordinat bidang tanah (meter)
    menggunakan transformasi perspektif (homografi 4 titik).
    """

    def __init__(
        self,
        image_points: list[list[float]] | list[tuple[float, float]],
        real_width_m: float,
        real_length_m: float,
    ) -> None:
        if len(image_points) != 4:
            raise ValueError("Calibration membutuhkan tepat 4 image_points (kiri-atas, kanan-atas, kanan-bawah, kiri-bawah).")
        if real_width_m <= 0 or real_length_m <= 0:
            raise ValueError("real_width_m dan real_length_m harus bernilai positif.")

        self.image_points = np.array(image_points, dtype=np.float32)
        self.real_width_m = float(real_width_m)
        self.real_length_m = float(real_length_m)

        # Target persegi panjang di koordinat dunia nyata (meter)
        world_points = np.array(
            [
                [0.0, 0.0],
                [self.real_width_m, 0.0],
                [self.real_width_m, self.real_length_m],
                [0.0, self.real_length_m],
            ],
            dtype=np.float32,
        )
        self._matrix = cv2.getPerspectiveTransform(self.image_points, world_points)

    @classmethod
    def from_config(cls, calibration_cfg: dict[str, Any]) -> "Calibration":
        """Membuat instance Calibration dari blok YAML kamera."""
        return cls(
            image_points=calibration_cfg["image_points"],
            real_width_m=float(calibration_cfg["real_width_m"]),
            real_length_m=float(calibration_cfg["real_length_m"]),
        )

    def contains(self, point: tuple[float, float]) -> bool:
        """Cek apakah titik piksel (x, y) berada di dalam atau tepat di tepi area Calibration."""
        return cv2.pointPolygonTest(self.image_points, (float(point[0]), float(point[1])), False) >= 0

    def to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        """Konversi satu titik piksel (x, y) ke koordinat meter (X, Y)."""
        src = np.array([[[point[0], point[1]]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src, self._matrix)
        return (float(dst[0, 0, 0]), float(dst[0, 0, 1]))
