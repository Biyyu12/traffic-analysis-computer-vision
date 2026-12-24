# Catatan Progres — Traffic Analytics (Computer Vision)

Terakhir diperbarui: 2026-12-24  
Status: **Milestone 1 selesai**, siap lanjut **Milestone 2** besok.

---

## 1. Dokumen Referensi Proyek
- [GLOSSARY.md](GLOSSARY.md) — kamus istilah domain (`Camera`, `Calibration`, `Vehicle`, `Violation`, `Overspeed`, `Wrong-Way`, `Counting Line`, `Passage`, `Evidence Snapshot`).
- [docs/adr/0001-edge-friendly-cv-pipeline.md](docs/adr/0001-edge-friendly-cv-pipeline.md) — alasan arsitektur pipeline CV yang ramah perangkat edge.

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

## 3. Yang Sudah Selesai (Milestone 1 — Setup & Video Source)
- `.gitignore` — ignore `.venv/`, video di `data/`, `snapshots/`, `*.db`, model `*.pt`/`*.onnx`.
- `requirements.txt` — dependensi Milestone 1 aktif (`opencv-python`, `numpy`, `PyYAML`).
- `config/cameras.yaml` — konfigurasi awal `cam-01`.
- `src/config.py` — loader konfigurasi YAML.
- `src/video_source.py` — abstraksi `VideoSource` (MP4/webcam/RTSP) + frame skipping otomatis.
- `scripts/test_video_source.py` — script uji tampilan frame & info stream.

### Catatan Konsep Penting Milestone 1
- **Timestamp file vs live**: Untuk MP4, `timestamp_s = raw_index / source_fps` agar estimasi kecepatan akurat tidak tergantung kecepatan komputer. Untuk live/RTSP, pakai `time.monotonic()`.
- **`stride` (jarak lompatan frame)**:
  - Rumus: `stride = round(source_fps / target_fps)`.
  - Contoh: 30 FPS dengan `target_fps: 10` → `stride = 3` (proses frame `0, 3, 6, ...`).
  - Ditampilkan di terminal untuk memastikan frame skipping aktif, mendeteksi salah setting `target_fps`, dan membantu menjaga keseimbangan antara **ringan di edge** (`stride` besar) vs **tracking tidak lepas** (`stride` kecil).

## 4. Peta Milestone Berikutnya
- [x] **Milestone 1**: Setup & Video Source
- [ ] **Milestone 2**: Deteksi & Tracking (`yolo11n` + ByteTrack) ← *lanjut besok*
- [ ] **Milestone 3**: Analitik Inti (`Counting Line`, `Calibration`, `Passage`, `Violation`, snapshot)
- [ ] **Milestone 4**: Database & API (SQLite, FastAPI REST + WebSocket, MJPEG, `X-API-Key`)
- [ ] **Milestone 5**: Dashboard Web (HTML/JS + Chart.js)
- [ ] **Milestone 6**: Edge Optimization (ekspor ONNX Runtime, tuning `imgsz` & `stride`, benchmark)

## 5. Cara Melanjutkan Besok
1. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Minta AI: *"Baca `point.md`, lalu lanjut Milestone 2 (deteksi `yolo11n` + ByteTrack)"*.
