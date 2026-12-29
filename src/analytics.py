"""
Analitik lalu lintas inti untuk Milestone 3:
- Counting Line & Passage (line crossing tepat sekali per Vehicle)
- Estimasi kecepatan (km/jam) berbasis Calibration homografi
- Deteksi Violation: Overspeed & Wrong-Way dengan deduplikasi per (camera_id, track_id, violation_type)
"""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np

from src.calibration import Calibration
from src.tracker import Vehicle


@dataclass(frozen=True)
class LaneZone:
    """Satu zona jalur (poligon piksel) beserta vektor arah yang diizinkan."""

    name: str
    polygon: np.ndarray  # shape (N, 2) float32 untuk cv2.pointPolygonTest
    allowed_dir: tuple[float, float]


def _normalize_direction(direction: tuple[float, float] | list[float]) -> tuple[float, float]:
    norm = math.hypot(direction[0], direction[1])
    if norm == 0:
        raise ValueError("allowed_direction tidak boleh vektor nol [0, 0].")
    return (float(direction[0]) / norm, float(direction[1]) / norm)


@dataclass(frozen=True)
class Passage:
    """Satu kejadian Vehicle melintasi Counting Line."""

    camera_id: str
    track_id: int
    class_name: str
    direction: str  # "allowed" atau "wrong_way"
    speed_kmh: float
    timestamp_s: float


@dataclass(frozen=True)
class Violation:
    """Satu anomali pelanggaran lalu lintas yang sudah dideduplikasi."""

    camera_id: str
    track_id: int
    class_name: str
    violation_type: str  # "overspeed" atau "wrong_way"
    speed_kmh: float
    speed_limit_kmh: float
    timestamp_s: float
    bbox: tuple[int, int, int, int]


@dataclass
class _TrackState:
    """Riwayat gerak sementara satu Vehicle untuk estimasi kecepatan, arah, dan crossing."""

    history: deque[tuple[float, tuple[int, int]]] = field(
        default_factory=lambda: deque(maxlen=6)
    )
    speed_history: deque[tuple[float, tuple[float, float]]] = field(
        default_factory=lambda: deque(maxlen=6)
    )
    counted: bool = False
    speed_kmh: float = 0.0
    wrong_way_streak: int = 0
    is_wrong_way: bool = False
    last_seen_s: float = 0.0


def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Cek apakah segmen gerak p1->p2 memotong garis Counting Line q1->q2."""
    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


class TrafficAnalytics:
    """
    Mesin analitik per Camera untuk menghasilkan Passage dan Violation.

    Args:
        camera_id: ID unik Camera.
        calibration: Objek Calibration homografi 4 titik.
        counting_line_start: Titik awal Counting Line (x1, y1) piksel.
        counting_line_end: Titik akhir Counting Line (x2, y2) piksel.
        speed_limit_kmh: Batas kecepatan untuk aturan Overspeed.
        allowed_direction: Vektor arah izin [dx, dy] dalam koordinat gambar.
        min_direction_px: Perpindahan minimum piksel sebelum menilai Wrong-Way (menghindari noise).
        min_speed_dt_s: Selisih waktu minimum untuk menghitung kecepatan agar stabil.
        max_stale_s: Hapus riwayat track jika tidak terlihat lebih lama dari nilai ini.
    """

    def __init__(
        self,
        camera_id: str,
        calibration: Calibration,
        counting_line_start: tuple[int, int],
        counting_line_end: tuple[int, int],
        speed_limit_kmh: float = 50.0,
        allowed_direction: tuple[float, float] = (0.0, 1.0),
        lanes: list[LaneZone] | None = None,
        min_direction_px: float = 25.0,
        min_wrong_way_frames: int = 4,
        min_speed_dt_s: float = 0.15,
        min_speed_points: int = 4,
        max_stale_s: float = 10.0,
    ) -> None:
        self.camera_id = camera_id
        self.calibration = calibration
        self.line_start = (int(counting_line_start[0]), int(counting_line_start[1]))
        self.line_end = (int(counting_line_end[0]), int(counting_line_end[1]))
        self.speed_limit_kmh = float(speed_limit_kmh)

        self.allowed_dir = _normalize_direction(allowed_direction)
        self.lanes: list[LaneZone] = lanes or []

        self.min_direction_px = float(min_direction_px)
        self.min_wrong_way_frames = int(min_wrong_way_frames)
        self.min_speed_dt_s = float(min_speed_dt_s)
        self.min_speed_points = int(min_speed_points)
        self.max_stale_s = float(max_stale_s)

        self._states: dict[int, _TrackState] = {}
        self._recorded_violations: set[tuple[str, int, str]] = set()

        self.total_passages: int = 0
        self.passages_by_class: dict[str, int] = {}
        self.violations_by_type: dict[str, int] = {}

    @classmethod
    def from_camera_config(cls, camera_cfg: dict[str, Any]) -> "TrafficAnalytics":
        """Membuat instance TrafficAnalytics langsung dari dict konfigurasi Camera YAML."""
        line = camera_cfg["counting_line"]
        direction = camera_cfg.get("allowed_direction", [0, 1])

        lanes: list[LaneZone] = []
        for lane_cfg in camera_cfg.get("lanes", []):
            poly = np.array(lane_cfg["polygon"], dtype=np.float32)
            if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
                raise ValueError(f"Polygon lane '{lane_cfg.get('name', '?')}' harus berisi minimal 3 titik [x, y].")
            lanes.append(
                LaneZone(
                    name=str(lane_cfg.get("name", "lane")),
                    polygon=poly,
                    allowed_dir=_normalize_direction(lane_cfg["allowed_direction"]),
                )
            )

        return cls(
            camera_id=str(camera_cfg["id"]),
            calibration=Calibration.from_config(camera_cfg["calibration"]),
            counting_line_start=tuple(line["start"]),
            counting_line_end=tuple(line["end"]),
            speed_limit_kmh=float(camera_cfg.get("speed_limit_kmh", 50.0)),
            allowed_direction=(float(direction[0]), float(direction[1])),
            lanes=lanes,
            min_speed_points=int(camera_cfg.get("min_speed_points", 4)),
        )

    def _get_allowed_dir(self, foot_point: tuple[int, int]) -> tuple[float, float] | None:
        """Cari allowed_direction sesuai poligon jalur tempat foot_point berada."""
        if not self.lanes:
            return self.allowed_dir

        for lane in self.lanes:
            # >= 0 artinya titik berada di dalam atau tepat di tepi poligon
            if cv2.pointPolygonTest(lane.polygon, foot_point, False) >= 0:
                return lane.allowed_dir
        return None

    def get_speed_kmh(self, track_id: int) -> float:
        """Mengembalikan estimasi kecepatan terakhir (km/jam) untuk track_id."""
        state = self._states.get(track_id)
        return state.speed_kmh if state is not None else 0.0

    def is_wrong_way(self, track_id: int) -> bool:
        """Mengembalikan True jika track_id sedang terdeteksi melawan arah."""
        state = self._states.get(track_id)
        return state.is_wrong_way if state is not None else False

    def _record_violation(
        self,
        vehicle: Vehicle,
        violation_type: str,
        speed_kmh: float,
        timestamp_s: float,
        out: list[Violation],
    ) -> None:
        key = (self.camera_id, vehicle.track_id, violation_type)
        if key in self._recorded_violations:
            return

        self._recorded_violations.add(key)
        self.violations_by_type[violation_type] = self.violations_by_type.get(violation_type, 0) + 1
        out.append(
            Violation(
                camera_id=self.camera_id,
                track_id=vehicle.track_id,
                class_name=vehicle.class_name,
                violation_type=violation_type,
                speed_kmh=speed_kmh,
                speed_limit_kmh=self.speed_limit_kmh,
                timestamp_s=timestamp_s,
                bbox=vehicle.bbox,
            )
        )

    def update(self, vehicles: list[Vehicle], timestamp_s: float) -> tuple[list[Passage], list[Violation]]:
        """Proses daftar Vehicle pada satu timestamp dan kembalikan Passage & Violation baru."""
        new_passages: list[Passage] = []
        new_violations: list[Violation] = []

        for v in vehicles:
            foot = v.foot_point
            in_calibration = self.calibration.contains(foot)

            state = self._states.get(v.track_id)
            if state is None:
                state = _TrackState()
                self._states[v.track_id] = state

            prev_entry = state.history[-1] if state.history else None
            state.history.append((timestamp_s, foot))
            state.last_seen_s = timestamp_s

            # 1) Estimasi kecepatan HANYA dari titik di dalam trapesium Calibration (cegah ekstrapolasi error)
            if in_calibration:
                world = self.calibration.to_world(foot)
                state.speed_history.append((timestamp_s, world))
                if len(state.speed_history) >= 6:
                    old_t, old_world = state.speed_history[0]
                    dt = timestamp_s - old_t
                    if dt >= self.min_speed_dt_s:
                        dist_m = math.hypot(world[0] - old_world[0], world[1] - old_world[1])
                        state.speed_kmh = (dist_m / dt) * 3.6

            # 2) Cek arah gerak terhadap allowed_direction milik jalur kendaraan (berbasis piksel, berlaku di seluruh frame)
            if len(state.history) >= 6:
                _, old_foot = state.history[0]
                dx = foot[0] - old_foot[0]
                dy = foot[1] - old_foot[1]
                disp_px = math.hypot(dx, dy)
                if disp_px >= self.min_direction_px:
                    target_dir = self._get_allowed_dir(foot)
                    if target_dir is not None:
                        dot = (dx / disp_px) * target_dir[0] + (dy / disp_px) * target_dir[1]
                        if dot < -0.35:
                            state.wrong_way_streak += 1
                        else:
                            state.wrong_way_streak = 0
                        # Konfirmasi beberapa frame berturut-turut agar kebal ID switch / jitter
                        state.is_wrong_way = state.wrong_way_streak >= self.min_wrong_way_frames
                    else:
                        state.wrong_way_streak = 0
                        state.is_wrong_way = False

            # 3) Cek Violation: Overspeed (hanya di dalam Calibration & cukup titik stabil) & Wrong-Way (deduplikasi otomatis)
            if (
                in_calibration
                and len(state.speed_history) >= self.min_speed_points
                and state.speed_kmh > self.speed_limit_kmh
            ):
                self._record_violation(v, "overspeed", state.speed_kmh, timestamp_s, new_violations)
            if state.is_wrong_way:
                self._record_violation(v, "wrong_way", state.speed_kmh, timestamp_s, new_violations)

            # 4) Cek Counting Line crossing tepat sekali per Vehicle
            if not state.counted and prev_entry is not None:
                _, prev_foot = prev_entry
                if _segments_intersect(prev_foot, foot, self.line_start, self.line_end):
                    state.counted = True
                    direction_label = "wrong_way" if state.is_wrong_way else "allowed"
                    self.total_passages += 1
                    self.passages_by_class[v.class_name] = self.passages_by_class.get(v.class_name, 0) + 1
                    new_passages.append(
                        Passage(
                            camera_id=self.camera_id,
                            track_id=v.track_id,
                            class_name=v.class_name,
                            direction=direction_label,
                            speed_kmh=state.speed_kmh,
                            timestamp_s=timestamp_s,
                        )
                    )

        # Bersihkan track lama agar penggunaan memori tetap ringan di perangkat edge
        stale_ids = [tid for tid, st in self._states.items() if (timestamp_s - st.last_seen_s) > self.max_stale_s]
        for tid in stale_ids:
            del self._states[tid]

        return new_passages, new_violations
