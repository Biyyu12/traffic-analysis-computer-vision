"""
Server FastAPI untuk Traffic Analytics (Milestone 4).

Endpoint utama:
- GET  /api/health
- GET  /api/cameras
- GET  /api/stats?camera_id=...&range=all
- GET  /api/passages?camera_id=...&class_name=...&range=all&limit=50&offset=0
- GET  /api/violations?camera_id=...&violation_type=...&range=all&limit=50&offset=0
- GET  /api/snapshots/{camera_id}/{filename}
- GET  /api/stream/{camera_id}  (MJPEG)
- WS   /ws/events               (realtime Passage & Violation)

Jalankan dari root project:
    uvicorn src.api:app --reload
"""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.config import load_camera_configs
from src.db import Database, get_stats, list_passages, list_violations
from src.pipeline import EventBroadcaster, PipelineManager

SNAPSHOT_DIR = Path("snapshots").resolve()
WEB_DIR = Path("web").resolve()


def _get_expected_api_key() -> str | None:
    key = os.getenv("TRAFFIC_API_KEY", "").strip()
    return key or None


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    api_key: str | None = Query(default=None),
) -> None:
    """Autentikasi API Key opsional. Jika TRAFFIC_API_KEY kosong, akses terbuka."""
    expected = _get_expected_api_key()
    if expected is None:
        return
    provided = x_api_key or api_key
    if provided != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key tidak valid atau tidak disertakan (header X-API-Key).",
        )


def create_app(
    database_url: str | None = None,
    auto_start: bool | None = None,
) -> FastAPI:
    db_url = database_url or os.getenv("TRAFFIC_DB_URL", "sqlite:///traffic.db")
    should_start = (
        auto_start
        if auto_start is not None
        else os.getenv("TRAFFIC_AUTO_START", "0").strip() not in ("0", "false", "False")
    )

    db = Database(db_url)
    broadcaster = EventBroadcaster()
    manager_holder: dict[str, PipelineManager] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.init_tables()
        broadcaster.attach_loop(asyncio.get_running_loop())
        cameras = load_camera_configs()
        manager = PipelineManager(cameras=cameras, db=db, broadcaster=broadcaster, snapshot_dir=SNAPSHOT_DIR)
        manager_holder["manager"] = manager
        if should_start:
            manager.start_all()
        try:
            yield
        finally:
            manager.stop_all()
            db.engine.dispose()

    app = FastAPI(
        title="Traffic Analytics API",
        version="0.4.0",
        description="REST API, WebSocket event stream, dan MJPEG stream untuk analitik lalu lintas berbasis Computer Vision.",
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.broadcaster = broadcaster
    app.state.manager_holder = manager_holder

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Dashboard belum tersedia.")
        return FileResponse(index_path, media_type="text/html")

    @app.get("/control", include_in_schema=False)
    def dashboard_control() -> FileResponse:
        control_path = WEB_DIR / "control.html"
        if not control_path.is_file():
            raise HTTPException(status_code=404, detail="Dashboard control belum tersedia.")
        return FileResponse(control_path, media_type="text/html")

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "api_key_enabled": _get_expected_api_key() is not None,
        }

    @app.get("/api/cameras", dependencies=[Depends(verify_api_key)], tags=["cameras"])
    def cameras() -> dict[str, Any]:
        manager = manager_holder.get("manager")
        return {"cameras": manager.list_cameras() if manager else []}

    @app.post("/api/cameras/{camera_id}/start", dependencies=[Depends(verify_api_key)], tags=["cameras"])
    def start_camera(camera_id: str) -> dict[str, Any]:
        manager = manager_holder.get("manager")
        if manager is None:
            raise HTTPException(status_code=503, detail="Pipeline manager belum siap.")
        result = manager.start_camera(camera_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' tidak ditemukan.")
        return {"camera": result}

    @app.post("/api/cameras/{camera_id}/stop", dependencies=[Depends(verify_api_key)], tags=["cameras"])
    def stop_camera(camera_id: str) -> dict[str, Any]:
        manager = manager_holder.get("manager")
        if manager is None:
            raise HTTPException(status_code=503, detail="Pipeline manager belum siap.")
        result = manager.stop_camera(camera_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' tidak ditemukan.")
        return {"camera": result}

    @app.get("/api/stats", dependencies=[Depends(verify_api_key)], tags=["analytics"])
    def stats(
        camera_id: str | None = Query(default=None),
        time_range: str = Query(default="all", alias="range"),
    ) -> dict[str, Any]:
        try:
            with db.session() as session:
                return get_stats(session, camera_id=camera_id, time_range=time_range)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/passages", dependencies=[Depends(verify_api_key)], tags=["analytics"])
    def passages(
        camera_id: str | None = Query(default=None),
        class_name: str | None = Query(default=None),
        time_range: str = Query(default="all", alias="range"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        try:
            with db.session() as session:
                items = list_passages(
                    session,
                    camera_id=camera_id,
                    class_name=class_name,
                    time_range=time_range,
                    limit=limit,
                    offset=offset,
                )
            return {"items": items, "count": len(items), "range": time_range}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/violations", dependencies=[Depends(verify_api_key)], tags=["analytics"])
    def violations(
        camera_id: str | None = Query(default=None),
        violation_type: str | None = Query(default=None),
        time_range: str = Query(default="all", alias="range"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        try:
            with db.session() as session:
                items = list_violations(
                    session,
                    camera_id=camera_id,
                    violation_type=violation_type,
                    time_range=time_range,
                    limit=limit,
                    offset=offset,
                )
            return {"items": items, "count": len(items), "range": time_range}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/snapshots/{camera_id}/{filename}", dependencies=[Depends(verify_api_key)], tags=["snapshots"])
    def snapshot(camera_id: str, filename: str) -> FileResponse:
        target = (SNAPSHOT_DIR / camera_id / filename).resolve()
        if not target.is_relative_to(SNAPSHOT_DIR) or not target.is_file():
            raise HTTPException(status_code=404, detail="Evidence Snapshot tidak ditemukan.")
        return FileResponse(target, media_type="image/jpeg")

    @app.get("/api/stream/{camera_id}", dependencies=[Depends(verify_api_key)], tags=["stream"])
    async def mjpeg_stream(camera_id: str) -> StreamingResponse:
        manager = manager_holder.get("manager")
        if manager is None or camera_id not in manager.workers:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' tidak ditemukan.")

        async def generate():
            while True:
                jpeg = manager.get_latest_jpeg(camera_id)
                if jpeg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(0.1)

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        expected = _get_expected_api_key()
        if expected is not None:
            provided = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key")
            if provided != expected:
                await websocket.close(code=1008)
                return

        await websocket.accept()
        queue = broadcaster.subscribe()
        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            broadcaster.unsubscribe(queue)

    return app


app = create_app()
