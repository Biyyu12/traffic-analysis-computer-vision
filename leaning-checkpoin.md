# Learning Checkpoint — Computer Vision & AI Engineer

**Tanggal:** 29 Desember 2026  
**Project:** Traffic Analytics (`computer-vision`)

---

## 1. Status Saat Ini
- **Sudah paham:** alur/proses sistem secara keseluruhan, serta dasar `Calibration` (homografi 4 titik).
- **Perlu diperdalam (sisi teknis):** API & concurrency (`FastAPI`, threading, streaming), Dashboard (`fetch`, MJPEG, WebSocket), serta ONNX export & ONNX Runtime.
- **Perubahan yang selesai hari ini:**
  - Video / kamera sekarang **mulai dalam keadaan STOP** secara default (`TRAFFIC_AUTO_START` default `"0"` di `src/api.py`).
  - Menambahkan endpoint `POST /api/cameras/{camera_id}/start` dan `POST /api/cameras/{camera_id}/stop` di `src/api.py`, serta `start_camera()` / `stop_camera()` di `src/pipeline.py`.
  - Membuat dashboard baru dengan tombol **Play** dan **Stop** tanpa menimpa file web lama:
    - `web/control.html` (akses di `http://127.0.0.1:8000/control`)
    - `web/control.js`
  - Verifikasi endpoint dengan FastAPI `TestClient` (semua status sesuai: awal `running: False`, `start` -> `True`, `stop` -> `False`, unknown -> `404`).

---

## 2. Catatan Teknis untuk Dipelajari Lebih Dalam

### A. API & Concurrency (`src/pipeline.py`, `src/api.py`)
- [ ] Memahami kenapa `CameraWorker` dijalankan di `threading.Thread` terpisah (inferensi YOLO *blocking*, supaya FastAPI tidak macet).
- [ ] Memahami fungsi `threading.Lock` (`_frame_lock`) untuk berbagi frame JPEG terbaru secara aman.
- [ ] Memahami `EventBroadcaster` (`loop.call_soon_threadsafe`) sebagai jembatan dari thread CV ke WebSocket (`asyncio`).
- [ ] Membedakan peran **REST API** (data/kontrol), **MJPEG** (`multipart/x-mixed-replace` via `StreamingResponse`), dan **WebSocket** (*push* event realtime).
- [ ] Memahami `@asynccontextmanager async def lifespan` untuk init DB saat startup & `stop_all()` saat shutdown.

### B. Dashboard (`web/control.html`, `web/control.js`)
- [ ] Trace alur `playCamera()` dan `stopCamera()` (state `isPlaying` & `busy` untuk mencegah double-click).
- [ ] Memahami cache-busting `?t=${Date.now()}` pada stream MJPEG dan `img.removeAttribute("src")` untuk menutup koneksi saat Stop.
- [ ] Memahami debouncing pada `scheduleRefresh()` (menunda 400 ms agar API tidak dibanjiri request saat event padat).

### C. ONNX & Edge Optimization (`scripts/export_onnx.py`, `scripts/benchmark.py`)
- [ ] Memahami peran `imgsz` (input tensor statis, tradeoff akurasi vs latensi) dan `opset` saat export ONNX.
- [ ] Memahami perbedaan **warmup**, **latency (ms/frame)**, dan **throughput (FPS)** di benchmark.
- [ ] Menyadari bahwa pipeline live saat ini masih hardcode `yolo11n.pt` di `CameraWorker` — belum membaca model `.onnx` dari konfigurasi kamera.

---

## 3. Rencana Lanjutan (Besok)

### Step 1 — Sambungkan ke CCTV Publik
- [ ] Cari 1 URL stream CCTV lalu lintas publik (`.m3u8` / `rtsp://` / `http://`).
- [ ] Uji koneksi dengan `python scripts/test_video_source.py`.
- [ ] Tambahkan mekanisme **auto-reconnect** di `src/video_source.py` saat koneksi live stream terputus (`not ok`).

### Step 2 — Kalibrasi Ulang Kamera Baru
- [ ] Ambil 1 screenshot frame dari CCTV publik.
- [ ] Tambahkan blok kamera baru (mis. `cam-02`) di `config/cameras.yaml`.
- [ ] Sesuaikan koordinat `counting_line`, `lanes` (`polygon` + `allowed_direction`), `calibration.image_points`, `real_width_m`, `real_length_m`, `speed_limit_kmh`, `conf`, dan `target_fps`.

### Step 3 — Integrasikan ONNX Runtime ke Pipeline Live
- [ ] Export model sesuai resolusi target:
  ```powershell
  python scripts/export_onnx.py --model yolo11n.pt --imgsz 640 --opset 12
  ```
- [ ] Tambahkan field `inference.model` (mis. `yolo11n.onnx`) di `config/cameras.yaml` (pastikan `inference.imgsz` sama dengan `--imgsz` saat export).
- [ ] Ubah `CameraWorker._run()` di `src/pipeline.py` agar membaca `inf_cfg.get("model", "yolo11n.pt")` dan meneruskannya ke `VehicleTracker`.

### Step 4 — Uji & Evaluasi
- [ ] Jalankan `uvicorn src.api:app --reload` lalu buka `http://127.0.0.1:8000/control`.
- [ ] Uji Play/Stop pada kamera CCTV publik.
- [ ] Cek apakah latensi inferensi masih di bawah budget frame (`1000 / target_fps` ms).
- [ ] Catat perbandingan `.pt` vs `.onnx` (FPS, latensi, dan stabilitas deteksi di kondisi nyata).

---

## 4. Referensi Cepat File Proyek
- [src/calibration.py](src/calibration.py) — transformasi perspektif 4 titik (`cv2.getPerspectiveTransform`)
- [src/video_source.py](src/video_source.py) — abstraksi MP4 / webcam / RTSP / HTTP stream
- [src/tracker.py](src/tracker.py) — wrapper YOLO + ByteTrack (mendukung `.pt` dan `.onnx`)
- [src/pipeline.py](src/pipeline.py) — `CameraWorker`, `PipelineManager`, `EventBroadcaster`
- [src/api.py](src/api.py) — FastAPI REST, MJPEG, WebSocket, route `/control`
- [web/control.html](web/control.html) & [web/control.js](web/control.js) — dashboard baru dengan tombol Play / Stop
- [config/cameras.yaml](config/cameras.yaml) — konfigurasi kamera, jalur, counting line, kalibrasi
- [scripts/export_onnx.py](scripts/export_onnx.py) — script export PyTorch ke ONNX
- [scripts/benchmark.py](scripts/benchmark.py) — benchmark latensi & FPS
