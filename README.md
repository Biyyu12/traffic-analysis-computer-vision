# Traffic Analytics — Computer Vision

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11n-ByteTrack-111F68)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Edge_Ready-005CED?logo=onnx&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-SQLAlchemy_2.0-003B57?logo=sqlite&logoColor=white)

Sistem analitik lalu lintas berbasis *computer vision*. Aplikasi ini mendeteksi dan melacak kendaraan, menghitung perlintasan pada garis virtual, mengestimasi kecepatan menggunakan kalibrasi homografi 4 titik, mendeteksi pelanggaran (*Overspeed* dan *Wrong-Way*), menyimpan bukti gambar, serta menyajikan dashboard web *realtime* melalui FastAPI.

---

## Demo

<video src="public/demo-video.mp4" controls width="100%">
  Browser Anda tidak mendukung pemutar video HTML5. Silakan tonton atau unduh langsung file <a href="public/demo-video.mp4">public/demo-video.mp4</a>.
</video>

> File video: [public/demo-video.mp4](public/demo-video.mp4)

---

## Fitur Utama

- **Deteksi & Tracking Kendaraan**: Menggunakan `yolo11n` dan **ByteTrack** untuk melacak 4 kelas kendaraan (`car`, `motorcycle`, `bus`, `truck`).
- **Frame Skipping & Resolusi Fleksibel**: Konfigurasi `target_fps`, `imgsz`, dan `conf` per kamera untuk menyeimbangkan akurasi dan efisiensi perangkat *edge*.
- **Estimasi Kecepatan Berbasis Homografi**: Kalibrasi 4 titik (`Calibration`) mengubah koordinat piksel (`foot_point`) ke meter dunia nyata (km/jam) di dalam area trapesium jalan.
- **Penghitungan Perlintasan (`Passage`)**: Setiap kendaraan dihitung tepat sekali saat melintasi `Counting Line`.
- **Deteksi Pelanggaran (`Violation`)**:
  - **Overspeed**: Kecepatan melebihi `speed_limit_kmh` di dalam area kalibrasi.
  - **Wrong-Way**: Kendaraan bergerak berlawanan arah terhadap zona jalur (`lanes` polygon), dilengkapi *debouncing* agar tahan terhadap *ID switch* atau *jitter* bounding box.
  - Deduplikasi pelanggaran per `(camera_id, track_id, violation_type)`.
- **Evidence Snapshot**: Menyimpan 1 gambar JPEG beranotasi setiap kali pelanggaran pertama kali terdeteksi di `snapshots/<camera_id>/`.
- **Backend API & Streaming Realtime**: FastAPI menyediakan REST API, autentikasi opsional `X-API-Key`, *MJPEG live stream*, WebSocket event *push*, dan dokumentasi Swagger interaktif (`/docs`).
- **Dashboard Web Ringan**: Antarmuka HTML/CSS/JS + Chart.js (disajikan langsung oleh FastAPI) dengan filter kamera & rentang waktu, tampilan *live stream*, grafik komposisi kelas kendaraan, modal *Evidence Snapshot*, dan mode terang/gelap.
- **Siap Edge Deployment (ONNX Runtime)**: Dilengkapi script ekspor `yolo11n.pt` → `yolo11n.onnx` dan script benchmark latensi/FPS.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Video Source<br/>(MP4 / Webcam / RTSP)"] --> B["Frame Skipping<br/>(VideoSource)"]
    B --> C["YOLO11n + ByteTrack<br/>(VehicleTracker)"]
    C --> D["Calibration & Analytics<br/>(Counting Line, Speed, Lanes)"]
    D --> E["SQLite + SQLAlchemy<br/>(Passage & Violation)"]
    D --> F["Evidence Snapshot<br/>(JPEG)"]
    D --> G["EventBroadcaster & MJPEG"]
    E --> H["FastAPI Server<br/>(REST / WS / Static)"]
    F --> H
    G --> H
    H --> I["Web Dashboard<br/>(HTML/JS + Chart.js)"]
```

Keputusan arsitektur terkait pipeline yang ramah *edge* didokumentasikan di [docs/adr/0001-edge-friendly-cv-pipeline.md](docs/adr/0001-edge-friendly-cv-pipeline.md).

---

## Struktur Proyek

```text
.
├── config/
│   └── cameras.yaml            # Konfigurasi kamera, lanes, counting_line, calibration
├── data/
│   └── README.md               # Tempat file video lokal (di-ignore oleh git)
├── docs/
│   ├── adr/
│   │   └── 0001-edge-friendly-cv-pipeline.md
│   └── panduan-kalibrasi-kecepatan.md
├── scripts/
│   ├── test_video_source.py    # Uji VideoSource & frame skipping
│   ├── test_tracker.py         # Uji deteksi + ByteTrack
│   ├── test_analytics.py       # Uji Counting Line, Calibration, Violation, Snapshot
│   ├── export_onnx.py          # Ekspor model PyTorch (.pt) ke ONNX
│   └── benchmark.py            # Benchmark latensi (ms/frame) & FPS
├── src/
│   ├── config.py               # Loader YAML konfigurasi kamera
│   ├── video_source.py         # Abstraksi sumber video (MP4/webcam/RTSP)
│   ├── tracker.py              # Vehicle dataclass & VehicleTracker
│   ├── calibration.py          # Homografi 4 titik & transformasi piksel -> meter
│   ├── analytics.py            # Mesin TrafficAnalytics (Passage & Violation)
│   ├── snapshot.py             # Penyimpan Evidence Snapshot JPEG
│   ├── db.py                   # Skema SQLAlchemy 2.0 & query statistik/riwayat
│   ├── pipeline.py             # Background worker per kamera, MJPEG, EventBroadcaster
│   └── api.py                  # Server FastAPI (REST, WebSocket, MJPEG, static web)
├── web/
│   ├── index.html              # Halaman dashboard utama
│   ├── styles.css              # Tema slate terang/gelap responsif
│   └── app.js                  # Integrasi REST API, MJPEG, dan WebSocket realtime
├── GLOSSARY.md                 # Kamus istilah domain proyek
├── point.md                    # Catatan progres & keputusan teknis
└── requirements.txt            # Daftar dependensi Python
```

---

## Prasyarat & Instalasi

- **Python**: 3.10+ (diuji pada `3.10.11`)
- **Opsional (GPU)**: CUDA-compatible GPU (PyTorch CUDA) untuk inferensi lebih cepat; CPU tetap didukung melalui PyTorch atau ONNX Runtime.

### 1. Clone Repositori

```bash
git clone https://github.com/Biyyu12/traffic-analysis-computer-vision.git
cd traffic-analysis-computer-vision
```

### 2. Buat & Aktifkan Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Pasang Dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Catatan GPU**: Jika ingin menjalankan PyTorch dengan GPU NVIDIA (CUDA), pasang `torch` dan `torchvision` dari index CUDA yang sesuai sebelum/sesudah `requirements.txt`, dengan tetap menjaga `numpy<2.0.0`.

### 4. Siapkan Video Uji

Letakkan file video rekaman jalan (misalnya `sample.mp4`) di dalam folder `data/`, atau ubah `source` di `config/cameras.yaml` menjadi indeks webcam (`0`) atau URL RTSP (`rtsp://...`).

---

## Konfigurasi Kamera

Seluruh pengaturan kamera berada di [config/cameras.yaml](config/cameras.yaml):

- **`source`** & **`loop`**: Path file MP4 lokal, angka indeks webcam, atau URL RTSP.
- **`inference`**: `imgsz`, `target_fps` (menentukan *frame skipping* / `stride`), dan `conf` (*confidence threshold*).
- **`speed_limit_kmh`**: Batas kecepatan untuk aturan pelanggaran *Overspeed*.
- **`lanes`**: Daftar poligon jalur beserta vektor arah yang diizinkan (`allowed_direction`) untuk jalan 2 arah.
- **`counting_line`**: Titik awal dan akhir garis hitung virtual (`start`, `end`).
- **`calibration`**: 4 titik sudut trapesium pada gambar (`image_points` urutan kiri-atas, kanan-atas, kanan-bawah, kiri-bawah) beserta ukuran nyata jalan (`real_width_m`, `real_length_m`).

Panduan lengkap cara menentukan titik kalibrasi homografi tersedia di [docs/panduan-kalibrasi-kecepatan.md](docs/panduan-kalibrasi-kecepatan.md).

---

## Menjalankan Aplikasi

Jalankan server FastAPI dari root proyek:

```bash
uvicorn src.api:app --reload
```

Setelah berjalan, akses melalui browser:

- **Dashboard Web**: `http://127.0.0.1:8000/`
- **Dokumentasi API (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/api/health`

### Environment Variables

| Variable | Default | Keterangan |
| --- | --- | --- |
| `TRAFFIC_API_KEY` | *(kosong / nonaktif)* | Jika diisi, seluruh endpoint `/api/*` (kecuali `/api/health`) dan `/ws/events` wajib menyertakan header `X-API-Key` atau query `?api_key=...`. |
| `TRAFFIC_DB_URL` | `sqlite:///traffic.db` | Connection string SQLAlchemy untuk database. |
| `TRAFFIC_AUTO_START` | `1` | Set `0` atau `false` untuk menonaktifkan background worker kamera saat startup. |

Contoh menjalankan dengan proteksi API Key (PowerShell):

```powershell
$env:TRAFFIC_API_KEY="rahasia-saya"
uvicorn src.api:app --reload
```

---

## Endpoint API & WebSocket

| Method | Path | Deskripsi |
| --- | --- | --- |
| `GET` | `/api/health` | Status server dan informasi apakah `TRAFFIC_API_KEY` aktif. |
| `GET` | `/api/cameras` | Daftar kamera beserta status worker. |
| `GET` | `/api/stats` | Ringkasan statistik & rata-rata kecepatan. Filter: `camera_id`, `range` (`all`, `5m`, `15m`, `1h`, `6h`, `24h`, `7d`). |
| `GET` | `/api/passages` | Riwayat perlintasan kendaraan. Filter: `camera_id`, `class_name`, `range`, `limit`, `offset`. |
| `GET` | `/api/violations` | Riwayat pelanggaran. Filter: `camera_id`, `violation_type`, `range`, `limit`, `offset`. |
| `GET` | `/api/snapshots/{camera_id}/{filename}` | Mengambil gambar *Evidence Snapshot* JPEG (dengan proteksi *path traversal*). |
| `GET` | `/api/stream/{camera_id}` | *Live stream* video beranotasi dalam format MJPEG. |
| `WS` | `/ws/events` | Stream JSON *realtime* untuk event `passage` dan `violation`. |

---

## Pengujian Modul & Optimasi Edge

### Uji Video Source & Frame Skipping
```bash
python scripts/test_video_source.py
```

### Uji Deteksi & ByteTrack
```bash
python scripts/test_tracker.py
python scripts/test_tracker.py --imgsz 640 --conf 0.51 --max-frames 60 --no-display
```

### Uji Analitik Inti & Evidence Snapshot
```bash
python scripts/test_analytics.py
python scripts/test_analytics.py --save-snapshots
python scripts/test_analytics.py --max-frames 60 --no-display
```

### Ekspor Model ke ONNX
```bash
python scripts/export_onnx.py
python scripts/export_onnx.py --model yolo11n.pt --imgsz 640 --opset 12
```

### Benchmark PyTorch vs ONNX Runtime
```bash
python scripts/benchmark.py --model yolo11n.pt --imgsz 640 --device cpu --frames 60
python scripts/benchmark.py --model yolo11n.onnx --imgsz 640 --device cpu --frames 60
```

---

## Hasil Benchmark CPU

Hasil pengujian pada `data/sample.mp4` (`29` frame setelah *warmup*, `conf=0.51`, `target_fps=10.0`):

| Model | `imgsz` | Device / Runtime | Rata-rata Latensi | Throughput | Rata-rata Deteksi |
| --- | ---: | --- | ---: | ---: | ---: |
| `yolo11n.pt` | `960` | CPU (PyTorch) | `68.4 ms/frame` | `14.6 FPS` | `9.6` |
| `yolo11n.pt` | `640` | CPU (PyTorch) | `42.0 ms/frame` | `23.8 FPS` | `7.8` |
| `yolo11n.onnx` | `640` | CPU (ONNX Runtime) | `40.1 ms/frame` | `24.9 FPS` | `8.4` |

---

## Status Pengembangan

- [x] **Milestone 1** — Setup & Abstraksi `VideoSource` + konfigurasi YAML
- [x] **Milestone 2** — Deteksi & Tracking (`yolo11n` + ByteTrack)
- [x] **Milestone 3** — Analitik Inti (`Counting Line`, `Calibration`, `Passage`, `Violation`, `Evidence Snapshot`)
- [x] **Milestone 4** — Database SQLite & FastAPI (REST, WebSocket, MJPEG, `X-API-Key`)
- [x] **Milestone 5** — Dashboard Web ringan (HTML/CSS/JS + Chart.js)
- [x] **Milestone 6** — Edge Optimization (ekspor ONNX Runtime & benchmark)

---

## Referensi Dokumentasi

- [GLOSSARY.md](GLOSSARY.md) — Kamus istilah domain resmi proyek.
- [docs/adr/0001-edge-friendly-cv-pipeline.md](docs/adr/0001-edge-friendly-cv-pipeline.md) — *Architecture Decision Record* pemilihan pipeline *edge-friendly*.
- [docs/panduan-kalibrasi-kecepatan.md](docs/panduan-kalibrasi-kecepatan.md) — Panduan kalibrasi homografi 4 titik dan konfigurasi `lanes`.
- [point.md](point.md) — Catatan progres dan pembelajaran per milestone.
