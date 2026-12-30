"""
Pipeline background per Camera untuk menjalankan CV + menyimpan ke SQLite + MJPEG + WebSocket.
"""

import asyncio
from collections.abc import Callable
import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from src.analytics import TrafficAnalytics
from src.db import Database, save_passage, save_violation
from src.snapshot import save_evidence_snapshot
from src.tracker import Vehicle, VehicleTracker
from src.video_source import VideoSource

logger = logging.getLogger(__name__)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (0, 220, 0),
    "motorcycle": (255, 180, 0),
    "bus": (0, 140, 255),
    "truck": (200, 100, 255),
}


def draw_frame_overlay(frame: np.ndarray, analytics: TrafficAnalytics, vehicles: list[Vehicle]) -> None:
    """Gambar overlay jalur, trapesium Calibration, Counting Line, dan Vehicle untuk MJPEG stream."""
    for lane in analytics.lanes:
        poly = lane.polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [poly], isClosed=True, color=(255, 0, 255), thickness=2)

    cal_pts = analytics.calibration.image_points.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [cal_pts], isClosed=True, color=(0, 255, 255), thickness=2)
    cv2.line(frame, analytics.line_start, analytics.line_end, (255, 200, 0), 3)

    for v in vehicles:
        x1, y1, x2, y2 = v.bbox
        speed = analytics.get_speed_kmh(v.track_id)
        wrong_way = analytics.is_wrong_way(v.track_id)
        overspeed = speed > analytics.speed_limit_kmh and analytics.calibration.contains(v.foot_point)

        color = (0, 0, 255) if (wrong_way or overspeed) else CLASS_COLORS.get(v.class_name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, v.foot_point, 4, color, -1)

        label = f"#{v.track_id} {v.class_name} {speed:.0f}km/h"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 6), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    v_over = analytics.violations_by_type.get("overspeed", 0)
    v_wrong = analytics.violations_by_type.get("wrong_way", 0)
    status = (
        f"{analytics.camera_id} | Passages={analytics.total_passages} "
        f"| Overspeed={v_over} | Wrong-Way={v_wrong} | Limit={analytics.speed_limit_kmh:.0f}km/h"
    )
    cv2.putText(frame, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


class EventBroadcaster:
    """Mengirim event JSON dari thread CV ke seluruh subscriber WebSocket secara thread-safe."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue[dict[str, Any]]] = set()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._queues.discard(q)

    def publish_threadsafe(self, event: dict[str, Any]) -> None:
        if self._loop is None or not self._queues:
            return
        self._loop.call_soon_threadsafe(self._dispatch, event)

    def _dispatch(self, event: dict[str, Any]) -> None:
        for q in list(self._queues):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


class CameraWorker:
    """Worker thread untuk satu Camera."""

    def __init__(
        self,
        camera_cfg: dict[str, Any],
        db: Database,
        on_event: Callable[[dict[str, Any]], None],
        model_path: str = "yolo11n.pt",
        snapshot_dir: str | Path = "snapshots",
        jpeg_quality: int = 80,
    ) -> None:
        self.camera_cfg = camera_cfg
        self.camera_id = str(camera_cfg["id"])
        self.db = db
        self.on_event = on_event
        self.model_path = model_path
        self.snapshot_dir = Path(snapshot_dir)
        self.jpeg_quality = jpeg_quality

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._running = False
        self._last_error: str | None = None
        self._frames_processed = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"worker-{self.camera_id}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._running = False

    def get_latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def status(self) -> dict[str, Any]:
        return {
            "id": self.camera_id,
            "name": self.camera_cfg.get("name", self.camera_id),
            "source": str(self.camera_cfg.get("source")),
            "running": self._running,
            "frames_processed": self._frames_processed,
            "last_error": self._last_error,
        }

    def _run(self) -> None:
        inf_cfg = self.camera_cfg.get("inference", {})
        target_fps = float(inf_cfg.get("target_fps", 10.0))
        imgsz = int(inf_cfg.get("imgsz", 640))
        conf = float(inf_cfg.get("conf", 0.25))
        loop_video = bool(self.camera_cfg.get("loop", True))
        raw_source = self.camera_cfg["source"]
        source = int(raw_source) if isinstance(raw_source, str) and raw_source.isdigit() else raw_source

        self._running = True
        self._last_error = None
        try:
            tracker = VehicleTracker(model_path=self.model_path, imgsz=imgsz, conf=conf)
            analytics = TrafficAnalytics.from_camera_config(self.camera_cfg)
            min_interval = (1.0 / target_fps) if target_fps > 0 else 0.0

            with VideoSource(source=source, target_fps=target_fps, loop=loop_video) as vs:
                for pkt in vs.frames():
                    if self._stop_event.is_set():
                        break
                    t_start = time.monotonic()

                    vehicles = tracker.track(pkt.image)
                    passages, violations = analytics.update(vehicles, pkt.timestamp_s)

                    if passages or violations:
                        with self.db.session() as session:
                            for p in passages:
                                rec = save_passage(session, p)
                                self.on_event({"type": "passage", "data": rec.to_dict()})
                            for v in violations:
                                snap_path = save_evidence_snapshot(pkt.image, v, output_dir=self.snapshot_dir)
                                rel_url = f"/api/snapshots/{v.camera_id}/{snap_path.name}"
                                rec = save_violation(session, v, snapshot_path=rel_url)
                                self.on_event({"type": "violation", "data": rec.to_dict()})

                    vis = pkt.image.copy()
                    draw_frame_overlay(vis, analytics, vehicles)
                    ok, encoded = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                    if ok:
                        with self._frame_lock:
                            self._latest_jpeg = encoded.tobytes()

                    self._frames_processed += 1

                    # Jaga pace pemutaran file MP4 agar stream MJPEG terasa natural (mendekati target_fps)
                    if vs.is_file and min_interval > 0:
                        elapsed = time.monotonic() - t_start
                        if elapsed < min_interval:
                            time.sleep(min_interval - elapsed)
        except Exception as exc:
            self._last_error = str(exc)
            logger.exception("Worker '%s' berhenti karena error: %s", self.camera_id, exc)
        finally:
            self._running = False


class PipelineManager:
    """Mengelola seluruh CameraWorker dan EventBroadcaster."""

    def __init__(
        self,
        cameras: list[dict[str, Any]],
        db: Database,
        broadcaster: EventBroadcaster,
        snapshot_dir: str | Path = "snapshots",
    ) -> None:
        self.db = db
        self.broadcaster = broadcaster
        self.snapshot_dir = Path(snapshot_dir)
        self.workers: dict[str, CameraWorker] = {
            str(cam["id"]): CameraWorker(
                camera_cfg=cam,
                db=db,
                on_event=broadcaster.publish_threadsafe,
                snapshot_dir=self.snapshot_dir,
            )
            for cam in cameras
        }

    def start_all(self) -> None:
        for worker in self.workers.values():
            worker.start()

    def stop_all(self) -> None:
        for worker in self.workers.values():
            worker.stop()

    def start_camera(self, camera_id: str) -> dict[str, Any] | None:
        worker = self.workers.get(camera_id)
        if worker is None:
            return None
        worker.start()
        return worker.status()

    def stop_camera(self, camera_id: str) -> dict[str, Any] | None:
        worker = self.workers.get(camera_id)
        if worker is None:
            return None
        worker.stop()
        return worker.status()

    def list_cameras(self) -> list[dict[str, Any]]:
        return [w.status() for w in self.workers.values()]

    def get_latest_jpeg(self, camera_id: str) -> bytes | None:
        worker = self.workers.get(camera_id)
        return worker.get_latest_jpeg() if worker is not None else None
