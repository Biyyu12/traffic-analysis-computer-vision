# Catatan Progres — Traffic Analytics (Computer Vision)

Terakhir diperbarui: 2026-12-29  
Status: **Semua milestone (1–6) selesai & teruji**.

---

## 1. Dokumen Referensi Proyek
- [GLOSSARY.md](GLOSSARY.md) — kamus istilah domain (`Camera`, `Calibration`, `Vehicle`, `Violation`, `Overspeed`, `Wrong-Way`, `Counting Line`, `Passage`, `Evidence Snapshot`).
- [docs/adr/0001-edge-friendly-cv-pipeline.md](docs/adr/0001-edge-friendly-cv-pipeline.md) — alasan arsitektur pipeline CV yang ramah perangkat edge.
- [docs/panduan-kalibrasi-kecepatan.md](docs/panduan-kalibrasi-kecepatan.md) — panduan belajar 5 langkah kalibrasi homografi 4 titik, estimasi kecepatan, dan sintaks `lanes`.

## 2. Ringkasan Keputusan Desain (`/grill-with-docs`)
- **Tujuan & Pola Kerja**: Project pembelajaran dengan pola *pair-programming* bertahap (AI menyiapkan kerangka & penjelasan, aku belajar/memodifikasi logika inti).
- **Perangkat Lokal**: Python `3.10.11`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)`. Tetap didesain ringan untuk **edge computing**.
- **Sumber Video (`Camera`)**: Mulai dari file MP4 lokal (`data/sample.mp4`), siap switch ke webcam (`0`) atau RTSP CCTV.
- **Kelas `Vehicle`**: 4 kelas pre-trained (`motorcycle`, `car`, `bus`, `truck`).
- **Aturan Hitung (`Passage`)**: *Line Crossing* — tiap `Vehicle` dihitung tepat sekali saat melintasi `Counting Line`.
- **Kalibrasi Kecepatan (`Calibration`)**: Homografi 4 titik manual per kamera di YAML (estimasi km/jam).
- **Anomali / `Violation`**:
  - `Overspeed` (melewati `speed_limit_kmh`)
  - `Wrong-Way` (berlawanan dengan `allowed_direction`)
  - Deduplikasi per `(camera_id, track_id, violation_type)` + simpan 1 **Evidence Snapshot** JPEG.
- **Pipeline CV**: `yolo11n` + **ByteTrack** (Ultralytics), `imgsz` & `target_fps` (frame skipping) terkonfigurasi, backend abstrak agar mudah diekspor ke **ONNX Runtime**.
- **Database & API**: SQLite + SQLAlchemy, FastAPI (REST + WebSocket + Swagger), API Key opsional (`X-API-Key`).
- **Dashboard**: HTML/JS + Chart.js ringan (langsung disajikan FastAPI) + **MJPEG stream**, filter rentang waktu kecepatan rata-rata (default `all`).

## 3. Yang Sudah Selesai
### Milestone 1 — Setup & Video Source
- `.gitignore` — ignore `.venv/`, video di `data/`, `snapshots/`, `*.db`, model `*.pt`/`*.onnx`.
- `requirements.txt` — dependensi Milestone 1 aktif (`opencv-python`, `numpy`, `PyYAML`).
- `config/cameras.yaml` — konfigurasi awal `cam-01`.
- `src/config.py` — loader konfigurasi YAML.
- `src/video_source.py` — abstraksi `VideoSource` (MP4/webcam/RTSP) + frame skipping otomatis.
- `scripts/test_video_source.py` — script uji tampilan frame & info stream.

#### Catatan Konsep Penting Milestone 1
- **Timestamp file vs live**: Untuk MP4, `timestamp_s = raw_index / source_fps` agar estimasi kecepatan akurat tidak tergantung kecepatan komputer. Untuk live/RTSP, pakai `time.monotonic()`.
- **`stride` (jarak lompatan frame)**:
  - Rumus: `stride = round(source_fps / target_fps)`.
  - Contoh: 30 FPS dengan `target_fps: 10` → `stride = 3` (proses frame `0, 3, 6, ...`).
  - Ditampilkan di terminal untuk memastikan frame skipping aktif, mendeteksi salah setting `target_fps`, dan membantu menjaga keseimbangan antara **ringan di edge** (`stride` besar) vs **tracking tidak lepas** (`stride` kecil).

### Milestone 2 — Deteksi & Tracking (`yolo11n` + ByteTrack)
- Environment GPU aktif: `torch==2.6.0+cu124` (`cuda: True`, RTX 4050 Laptop GPU), `torchvision==0.21.0+cu124`, `ultralytics==8.4.260`, tetap menjaga `numpy<2.0.0`.
- `requirements.txt` — mengaktifkan `ultralytics>=8.3.0`.
- `src/tracker.py` — dataclass `Vehicle` (dengan `center` & `foot_point`), filter 4 kelas COCO (`car`, `motorcycle`, `bus`, `truck`), dan abstraksi `VehicleTracker` memakai `yolo11n.pt` + ByteTrack.
- `scripts/test_tracker.py` — script uji deteksi + tracking dengan overlay bbox, `track_id`, kelas, `foot_point`, dan opsi `--device`, `--imgsz`, `--conf`, `--max-frames`, `--no-display`.
- Hasil tuning visual `cam-01` (`data/sample.mp4`, `1280x720 @ 30 FPS`):
  - `target_fps: 15` (`stride=2`): menjaga stabilitas tracking kendaraan di jalur kanan.
  - `imgsz: 960`: kendaraan kecil di jalur kanan terdeteksi dan ter-track dengan baik (sebelumnya di `640` banyak terlewat).
  - `conf: 0.51`: menghilangkan *false positive* billboard yang sempat terdeteksi sebagai `bus`.

#### Catatan Konsep Penting Milestone 2
- **`foot_point` (tengah-bawah bbox)**: Lebih akurat daripada titik tengah bbox untuk diproyeksikan ke bidang jalan saat homografi (`Calibration`) dan pengecekan `Counting Line` di Milestone 3.
- **Catatan `pip` 23.0.1**: Di-upgrade ke `26.3.1` untuk menghindari error metadata `typing-extensions` saat memasang `torch` dari index CUDA.

### Milestone 3 — Analitik Inti (`Counting Line`, `Calibration`, `Passage`, `Violation`, `Evidence Snapshot`)
- `src/calibration.py` — kelas `Calibration` berbasis homografi 4 titik (`cv2.getPerspectiveTransform`) untuk konversi `foot_point` piksel → meter dunia nyata.
- `src/analytics.py` — dataclass `LaneZone`, `Passage`, & `Violation`, serta mesin `TrafficAnalytics`:
  - `Counting Line` crossing tepat sekali per `Vehicle`.
  - Estimasi kecepatan `km/jam` (rolling window 6 titik).
  - Deteksi `Wrong-Way` per jalur (`lanes` + `cv2.pointPolygonTest`) untuk jalan 2 arah.
  - Debouncing **`wrong_way_streak`** (`min_wrong_way_frames=4`) agar kebal *ID switch* ByteTrack / jitter bbox.
  - Deduplikasi pelanggaran per `(camera_id, track_id, violation_type)` & pembersihan track lama.
- `src/snapshot.py` — `save_evidence_snapshot()` menyimpan 1 JPEG beranotasi per `Violation` di `snapshots/<camera_id>/` dengan kotak latar belakang gelap agar label terbaca di atas langit terang.
- `scripts/test_analytics.py` — script uji visual & headless (`--no-display`, `--save-snapshots`) lengkap dengan overlay poligon `lanes` (ungu), `Calibration` (kuning), `Counting Line` (biru), kecepatan, dan status pelanggaran.
- Hasil verifikasi penuh (`data/sample.mp4`, seluruh **314 frame / 31.4 detik**, `imgsz=960`, `conf=0.51`, `target_fps=10.0`):
  - `Total Passage: 58` (`car: 54`, `truck: 3`, `bus: 1`).
  - `Total Violation: {}` — *false positive* `#195` di jalur kanan sudah hilang.
- PR opsional sebelum/sesudah Milestone 4:
  - Sesuaikan `calibration.real_width_m` / `real_length_m` & 4 titik trapesium mengikuti [docs/panduan-kalibrasi-kecepatan.md](docs/panduan-kalibrasi-kecepatan.md) (estimasi awal masih `3.5–15 km/jam` karena `10m × 25m` terlalu kecil untuk tol 6 lajur).

### Milestone 4 — Database & API (SQLite + SQLAlchemy + FastAPI)
- `requirements.txt` — mengaktifkan `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `sqlalchemy>=2.0.0`, `websockets>=12.0`.
- `config/cameras.yaml` — kalibrasi trapesium diperbarui (`[511, 300]`, `[764, 300]`, `[1232, 600]`, `[18, 600]`, `27.0 × 85.0 m`), `counting_line` di `y = 450`, `speed_limit_kmh: 110`.
- `src/calibration.py` & `src/analytics.py` — pembatasan estimasi kecepatan & `Overspeed` hanya di dalam trapesium `calibration` (`Calibration.contains()` + `speed_history` terpisah dari `history`).
- `src/db.py` — database SQLite + SQLAlchemy 2.0 (`PassageRecord`, `ViolationRecord`), helper simpan & query filter `range` (`all`, `5m`, `15m`, `1h`, `6h`, `24h`, `7d`).
- `src/pipeline.py` — `CameraWorker` (background thread per kamera), `PipelineManager`, dan `EventBroadcaster` thread-safe untuk MJPEG stream + WebSocket push.
- `src/api.py` — server FastAPI dengan autentikasi opsional `X-API-Key` (`TRAFFIC_API_KEY`):
  - `GET /api/health`, `GET /api/cameras`, `GET /api/stats?range=all`
  - `GET /api/passages`, `GET /api/violations`
  - `GET /api/snapshots/{camera_id}/{filename}` (proteksi path traversal)
  - `GET /api/stream/{camera_id}` (MJPEG stream)
  - `WS /ws/events` (event `passage` & `violation` realtime)
- Verifikasi otomatis: seluruh endpoint REST, filter `range`, validasi `400`, auth `X-API-Key` (`401`/`200`), dan WebSocket push lulus uji (`TestClient`).

### Milestone 5 — Dashboard Web (HTML/JS + Chart.js)
- `web/index.html` — dashboard ringan disajikan langsung oleh FastAPI di `/`, berisi header filter kamera & rentang waktu (`range=all` default), live MJPEG stream dengan tombol Jeda/Lanjutkan, ringkasan metrik nyata, grafik Chart.js komposisi kelas kendaraan (`defer`), tab Pelanggaran & Perlintasan dengan filter aktif, modal Evidence Snapshot (`<dialog>`), modal konfigurasi `X-API-Key`, dan toggle mode Terang/Gelap.
- `web/styles.css` — tema slate terang/gelap dengan kontras AA, aksen biru baja tunggal, warna semantik khusus status nyata, responsif mobile (tap target ≥44px), `:focus-visible`, `cursor: pointer`, dan dukungan `prefers-reduced-motion`.
- `web/app.js` — terhubung penuh ke REST API (`/api/cameras`, `/api/stats`, `/api/passages`, `/api/violations`, `/api/snapshots/*`), MJPEG (`/api/stream/*`), dan WebSocket realtime (`/ws/events`) dengan auto-reconnect + state loading/kosong/error yang jelas.
- `src/api.py` — mount folder `web/` di `/static` dan serve `web/index.html` di `/`.
- Verifikasi: `GET /`, `/static/styles.css`, `/static/app.js`, seluruh endpoint REST, `X-API-Key`, dan WebSocket push lulus uji (`TestClient`).

### Milestone 6 — Edge Optimization (ONNX Runtime & Benchmark)
- `requirements.txt` — mengaktifkan `onnx>=1.16.0` dan `onnxruntime>=1.19.0` (tetap menjaga `numpy==1.26.4`).
- `scripts/export_onnx.py` — ekspor `yolo11n.pt` → `yolo11n.onnx` (`10.21 MB`, `imgsz=640`, `opset=12`, selesai dalam `1.3 s`).
- `scripts/benchmark.py` — benchmark latensi (`ms/frame`), FPS, dan rata-rata deteksi menggunakan `VideoSource` + `VehicleTracker`.
- Hasil benchmark CPU (`data/sample.mp4`, `29` frame setelah warmup, `conf=0.51`, `target_fps=10.0`):
  - `yolo11n.pt` (`imgsz=960`, CPU): `68.4 ms` (`14.6 FPS`, `avg_det=9.6`)
  - `yolo11n.pt` (`imgsz=640`, CPU): `42.0 ms` (`23.8 FPS`, `avg_det=7.8`)
  - `yolo11n.onnx` (`imgsz=640`, CPU ONNX Runtime): `40.1 ms` (`24.9 FPS`, `avg_det=8.4`)

## 4. Peta Milestone Berikutnya
- [x] **Milestone 1**: Setup & Video Source
- [x] **Milestone 2**: Deteksi & Tracking (`yolo11n` + ByteTrack)
- [x] **Milestone 3**: Analitik Inti (`Counting Line`, `Calibration`, `Passage`, `Violation`, snapshot)
- [x] **Milestone 4**: Database & API (SQLite, FastAPI REST + WebSocket, MJPEG, `X-API-Key`)
- [x] **Milestone 5**: Dashboard Web (HTML/JS + Chart.js)
- [x] **Milestone 6**: Edge Optimization (ekspor ONNX Runtime, tuning `imgsz` & `stride`, benchmark)

## 5. Cara Melanjutkan Besok
1. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Pelajari panduan kalibrasi di [docs/panduan-kalibrasi-kecepatan.md](docs/panduan-kalibrasi-kecepatan.md) (opsional: minta dibuatkan `scripts/pick_points.py` untuk klik 4 titik langsung dari video).
3. Minta AI: *"Baca `point.md`, lalu lanjut Milestone 4 (Database SQLite & FastAPI)"*.
