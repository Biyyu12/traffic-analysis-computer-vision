# Panduan Kalibrasi & Estimasi Kecepatan (`Calibration`)

Dokumentasi belajar ini menjelaskan cara menganalisis, mengkalibrasi, dan memvalidasi estimasi kecepatan kendaraan agar mendekati nilai sebenarnya di dunia nyata — dapat diterapkan ke **kamera atau video apa pun**.

---

## 1. Rumus Dasar Kecepatan

$$\text{kecepatan (km/jam)} = \frac{\Delta s \text{ (meter)}}{\Delta t \text{ (detik)}} \times 3.6$$

- **$\Delta t$ (selisih waktu)** di pipeline kita sudah akurat:
  - Video MP4: `raw_index / source_fps` (tidak dipengaruhi kecepatan/lambatnya komputer).
  - Live / RTSP / webcam: `time.monotonic()`.
- **$\Delta s$ (jarak dalam meter)** adalah sumber error terbesar karena kamera memiliki **distorsi perspektif**:
  `50 piksel` di bagian bawah gambar bisa setara `2 meter`, sedangkan `50 piksel` di kejauhan bisa setara `20 meter`.

---

## 2. Konsep Homografi 4 Titik

Bayangkan membentangkan **karpet persegi panjang datar** di atas permukaan aspal:
- Di layar kamera (2D miring), karpet tampak sebagai **trapesium** (`image_points` dalam **piksel**).
- Di dunia nyata (tampak atas / *bird's-eye view*), karpet adalah **persegi panjang** berukuran `real_width_m` × `real_length_m` (**meter**).

`cv2.getPerspectiveTransform()` di [`src/calibration.py`](../src/calibration.py) menghitung matriks 3×3 untuk mengubah setiap posisi ban kendaraan (`foot_point`, titik tengah-bawah bounding box) menjadi koordinat datar `(X, Y)` dalam meter.

---

## 3. Kenapa Hasil Awal di `data/sample.mp4` Masih Rendah?

Pada uji 314 frame awal (`real_width_m: 10.0`, `real_length_m: 25.0`), estimasi kecepatan terbaca:
- Jalur kanan: `~12–15 km/jam`
- Jalur kiri: `~3.5–5 km/jam`

Penyebab umumnya:
1. **Ukuran asli (`real_width_m` & `real_length_m`) terlalu kecil**  
   Video `data/sample.mp4` menampilkan jalan tol **6 lajur + median + bahu jalan**:
   - Lebar 1 lajur jalan tol ≈ `3.5–3.7 m` → total lebar ≈ **`24–30 m`** (bukan `10 m`).
   - 1 siklus marka putus-putus + celahnya ≈ `8–12 m`. Jika trapesium mencakup ~7–8 siklus → panjang ≈ **`60–80 m`** (bukan `25 m`).
2. **Sisi trapesium belum sejajar garis lajur / terlalu dekat cakrawala (*horizon*)**  
   Di dekat horizon, pergeseran `2–3 piksel` pada bounding box bisa setara beberapa **meter**. Jika sisi kiri/kanan trapesium tidak sejajar marka tepi jalan, bidang transformasi akan "melar" sebelah sehingga skala kiri & kanan berbeda jauh.
3. **Ekstrapolasi di luar trapesium**  
   Semakin jauh kendaraan berada di luar 4 titik kalibrasi, semakin besar error estimasi perspektifnya.

---

## 4. Langkah Kalibrasi untuk Kamera / Video Apa Pun (5 Step)

### Step 1 — Ambil 1 Frame Referensi
Gunakan frame pada resolusi asli kamera/video (misal `1280×720`).

### Step 2 — Pilih 4 Titik di Permukaan Aspal
- Pilih titik yang benar-benar menempel di **aspal datar** (bukan pagar, pohon, atau atap mobil).
- Fokus di area **tengah-bawah** (hindari terlalu dekat cakrawala).
- Ikuti **garis tepi aspal / marka lajur** sebagai sisi miring kiri & kanan.
- Pastikan sisi atas dan sisi bawah sejajar horizontal (melintang jalan).

### Step 3 — Masukkan ke `config/cameras.yaml` dengan Urutan yang Benar
Koordinat OpenCV: `(0, 0)` di pojok kiri-atas, `x` ke **kanan**, `y` ke **bawah**.

```yaml
calibration:
  # Urutan WAJIB: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah
  image_points:
    - [x1, y1] # 1. kiri-atas
    - [x2, y2] # 2. kanan-atas
    - [x3, y3] # 3. kanan-bawah
    - [x4, y4] # 4. kiri-bawah
  real_width_m: 26.0
  real_length_m: 70.0
```

> **Peringatan:** Urutan titik yang tertukar akan membuat bidang transformasi terpelintir dan estimasi kecepatan menjadi tidak valid.

### Step 4 — Tentukan Ukuran Dunia Nyata (`real_width_m`, `real_length_m`)
- **Lokasi kamera nyata (CCTV)**: buka **Google Maps → klik kanan → Measure distance** untuk mengukur langsung lebar jalan dan panjang segmen antar tiang/marka.
- **Video dataset / internet (lokasi tidak diketahui)**: gunakan acuan ukuran standar:
  | Objek Referensi | Perkiraan Ukuran |
  | --- | --- |
  | Lebar 1 lajur jalan raya / tol | `~3.2 – 3.7 m` |
  | Panjang 1 mobil sedan / hatchback | `~4.0 – 4.5 m` |
  | 1 siklus marka putus-putus jalan tol (garis + celah) | `~8 – 12 m` |

  *Tips:* Hitung berapa siklus marka putus-putus yang berada di antara sisi atas dan sisi bawah trapesium, lalu kalikan dengan `~9 m` (contoh: 8 siklus ≈ `72 m`).

### Step 5 — Validasi Manual (*Sanity Check*)
1. Pilih 1 kendaraan yang melewati trapesium dengan jelas.
2. Catat waktu ban menyentuh sisi atas ($t_1$) dan sisi bawah ($t_2$).
3. Hitung manual:
   $$v_{\text{manual}} = \frac{\text{real\_length\_m}}{t_2 - t_1} \times 3.6$$
4. Bandingkan dengan angka kecepatan pada `scripts/test_analytics.py`.
   - Jika terbaca **setengahnya** dari $v_{\text{manual}}$, naikkan `real_length_m` sebesar 2×.
   - Jika arus jalur kiri dan kanan sama-sama lancar, pastikan kecepatan keduanya **sebanding** (tidak jomplang 3× lipat).

---

## 5. Sintaks Singkat Zona Jalur (`lanes`) untuk Jalan 2 Arah

Untuk mencegah *false positive* `Wrong-Way` pada jalan 2 arah, definisikan poligon per jalur di `config/cameras.yaml`:

```yaml
lanes:
  - name: jalur_kiri
    polygon:
      - [0, 200]     # kiri-atas
      - [640, 200]   # kanan-atas
      - [640, 720]   # kanan-bawah
      - [0, 720]     # kiri-bawah
    allowed_direction: [0, -1] # bergerak ke atas

  - name: jalur_kanan
    polygon:
      - [640, 200]
      - [1280, 200]
      - [1280, 720]
      - [640, 720]
    allowed_direction: [0, 1]  # bergerak ke bawah
```

- Minimal 3 titik `[x, y]` berurutan mengelilingi jalur (tidak boleh menyilang).
- Boleh berbentuk **trapesium** mengikuti perspektif jalan.
- Usahakan antar poligon tidak bertumpang tindih.
