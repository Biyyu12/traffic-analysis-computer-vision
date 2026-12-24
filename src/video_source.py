from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np


@dataclass
class FramePacket:
    """Satu frame yang sudah siap diproses pipeline CV."""

    frame_index: int
    timestamp_s: float
    image: np.ndarray


class VideoSource:
    """
    Abstraksi sumber video untuk satu Camera.

    Mendukung:
    - File video lokal (MP4, AVI, dll.)
    - Webcam lokal (index int seperti 0, 1)
    - Stream CCTV (URL RTSP/HTTP)

    Dilengkapi frame skipping berbasis target_fps agar hemat komputasi di edge device.
    """

    def __init__(
        self,
        source: str | int,
        target_fps: float = 10.0,
        loop: bool = False,
    ) -> None:
        self.source = source
        self.target_fps = target_fps
        self.loop = loop
        self.is_file = isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://"))

        self._cap: cv2.VideoCapture | None = None
        self.source_fps: float = 0.0
        self.width: int = 0
        self.height: int = 0

    def open(self) -> None:
        """Membuka koneksi video capture."""
        if self.is_file:
            path = Path(str(self.source))
            if not path.exists():
                raise FileNotFoundError(
                    f"File video tidak ditemukan: {path}. "
                    "Letakkan video MP4 jalanan di folder data/ atau ubah 'source' di config/cameras.yaml."
                )

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka VideoSource: {self.source}")

        self._cap = cap
        self.source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def close(self) -> None:
        """Menutup koneksi video capture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _compute_frame_stride(self) -> int:
        """
        Menghitung berapa frame yang dilewati agar mendekati target_fps.
        Contoh: video 30 FPS dengan target_fps=10 -> stride = 3 (ambil frame ke 0, 3, 6, ...).
        """
        if self.target_fps <= 0 or self.source_fps <= 0:
            return 1
        return max(1, round(self.source_fps / self.target_fps))

    def frames(self) -> Generator[FramePacket, None, None]:
        """Yield FramePacket secara berurutan dengan frame skipping otomatis."""
        if self._cap is None:
            raise RuntimeError("VideoSource belum dibuka. Gunakan 'with VideoSource(...) as vs:'.")

        stride = self._compute_frame_stride()
        raw_index = 0
        start_time = time.monotonic()

        while True:
            ok, frame = self._cap.read()
            if not ok:
                if self.is_file and self.loop:
                    # Ulangi file MP4 dari frame awal
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    raw_index = 0
                    continue
                break

            if raw_index % stride == 0:
                if self.is_file:
                    # Untuk file video, timestamp berbasis posisi frame lebih akurat untuk hitung kecepatan
                    timestamp_s = raw_index / self.source_fps
                else:
                    # Untuk webcam/RTSP live, gunakan monotonic clock
                    timestamp_s = time.monotonic() - start_time

                yield FramePacket(
                    frame_index=raw_index,
                    timestamp_s=timestamp_s,
                    image=frame,
                )

            raw_index += 1
