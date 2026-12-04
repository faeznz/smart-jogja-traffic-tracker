# Pantau Jogja CCTV

Aplikasi lokal untuk melihat CCTV pada 18 titik koridor jalan Yogyakarta dan menghitung kendaraan dengan YOLO26n. Backend FastAPI memakai Python; frontend React + Vite.

## Kamera pilihan

| No. | Jalan | Tipe | Titik CCTV Pemkot |
|---:|---|---|---|
| 1 | Magelang | 4/2-T | Simpang Borobudur Plaza |
| 2 | Tugu | 4/2-T | Selatan Tugu |
| 3 | Kaliurang | 2/2-TT | Simpang Terban View Utara |
| 4 | Affandi | 4/2-T | Simpang Demangan View Utara |
| 5 | Adisucipto | 4/2-T | Simpang DeBritto View Utara |
| 6 | Gedong Kuning | 2/2-TT | Simpang Gedongkuning (PTZ) |
| 7 | Simpang Rejo Winangun | 2/2-TT | Simpang Rejowinangun View Timur |
| 8 | Giwangan | 2/2-TT | Simpang Tegalgendu V. Selatan |
| 9 | Wirosaban | 2/2-TT | Simpang Wirosaban View Utara |
| 10 | Imogiri Barat | 2/2-TT | Simpang Pasar Telo View Selatan |
| 11 | Parangtritis | 2/2-TT | Simpang Jogokariyan V. Selatan |
| 12 | Bantul | 4/2-T | Simpang Jokteng Kulon (PTZ) |
| 13 | Bugisan | 2/2-TT | Simpang Sugeng Jeroni (Bugisan) 1 |
| 14 | Wirobrajan | 4/2-T | Simpang Wirobrajan (PTZ) |
| 15 | Godean | 4/2-T | Simpang Jati Kencana V. Barat |
| 16 | Juadi | Belum diketahui | Jl. Juadi (Pojok Utara-Barat Telkom) |
| 17 | Simpang Glagahsari | Belum diketahui | Simpang Glagahsari |
| 18 | Simpang Gambiran | Belum diketahui | Simpang Gambiran View Timur |

Kamera mewakili simpang pada koridor; arah pandang kamera, terutama PTZ, bisa berubah. Untuk ruas tanpa ID Pemkot, aplikasi mencari titik yang dikonfigurasi di katalog Pemprov DIY. Jika tidak ditemukan, ruas tetap tampil tetapi tidak masuk sesi penghitungan.

## Instalasi

### Image rilis (Docker)

Setelah workflow dan Dockerfile ada pada commit rilis, kirim tag untuk membangun dan menerbitkan image ke GitHub Container Registry. Push branch biasa tidak menjalankan workflow.

```bash
git tag v1.0.1
git push origin v1.0.1
```

Setelah job **Publish Arus Jogja image** berhasil, satu tag di GHCR memuat varian `linux/amd64` dan `linux/arm64`. Docker memilih arsitektur saat image ditarik. Gunakan Docker Engine di Linux atau Docker Desktop di macOS (Intel/Apple Silicon) dan Windows (mode Linux containers, misalnya dengan WSL 2). Volume `/data` menyimpan riwayat dan area hitung saat container diganti.

```bash
docker run -d --name arus-jogja -p 8000:8000 -v arus-data:/data ghcr.io/faeznz/smart-jogja-traffic-tracker:v1.0.1
```

### 1. Siapkan kebutuhan

- Git untuk mengunduh project.
- Python 3.9+ beserta modul `venv` dan `pip`.
- Node.js 22 LTS atau versi LTS lebih baru, beserta npm.
- Koneksi internet untuk memasang dependensi dan mengakses CCTV.

### 2. Unduh project

```bash
git clone https://github.com/faeznz/smart-jogja-traffic-tracker.git
cd smart-jogja-traffic-tracker
```

### 3. Buat dan aktifkan virtual environment

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### 4. Pasang dependensi

Jalankan dari root project setelah virtual environment aktif:

```bash
python -m pip install -r backend/requirements.txt
npm --prefix frontend ci
```

### 5. Jalankan aplikasi

```bash
python run.py
```

Buka `http://localhost:8000`. Frontend dan API berjalan pada origin/port yang sama; endpoint API diawali `/api` dan Swagger tersedia di `http://localhost:8000/api/docs`. `python run.py` membangun frontend terlebih dahulu, lalu menjalankan server.

Untuk menjalankan ulang, aktifkan virtual environment dan jalankan `python run.py` dari root project. Hentikan server dengan `Ctrl+C`.

## Cara pengambilan stream CCTV

Stream kamera tersedia melalui situs [CCTV Jogja Istimewa](https://cctv.jogjaprov.go.id). URL stream dapat diambil langsung melalui browser atau melalui API katalog kamera.

### Melalui browser

1. Buka `https://cctv.jogjaprov.go.id` di Chrome atau Firefox.
2. Tekan `F12` atau `Ctrl+Shift+I` untuk membuka Developer Tools, lalu pilih tab **Network** sebelum memilih kamera. Jika daftar request kosong, muat ulang halaman.
3. Cari dan buka kamera yang ingin dilihat pada situs.
4. Ketik `m3u8` pada filter Network saat video diputar.
5. Pilih request playlist, lalu salin **Request URL** pada bagian **Headers**. URL tersebut adalah alamat stream CCTV yang dipilih.

URL `.m3u8` merupakan playlist HLS yang merujuk ke segmen video, bukan halaman web atau file video tunggal. Jika kamera tidak memuat video, coba kamera lain yang sedang online.

### Melalui API sumber

Contoh berikut dijalankan di terminal Linux/macOS atau Git Bash. Ambil katalog untuk mengetahui nama dan `slug` kamera:

```bash
curl --get 'https://cctv.jogjaprov.go.id/api/v1/location-pins' \
  --data-urlencode 'filter[has_slug]=true' \
  --data-urlencode 'filter[disabled]=false' \
  --data-urlencode 'fields[location-pins]=name,alias_name,slug,connected'
```

Gunakan `slug` dari katalog untuk meminta URL stream. Contoh untuk Simpang Monjali view Selatan:

```bash
curl --get 'https://cctv.jogjaprov.go.id/api/v1/location-pins' \
  --data-urlencode 'filter[slug]=simpang-monjali-view-selatan' \
  --data-urlencode 'fields[location-pins]=name,alias_name,stream_url,connected'
```

Ambil nilai `data[0].attributes.stream_url` dari respons JSON. URL dan ketersediaan kamera dapat berubah, jadi ambil dari API saat dibutuhkan.

### Alur di project ini

- `GET /api/cameras` menampilkan semua koridor sesuai urutan `CAMERA_ROUTES` di `backend/main.py`, termasuk `road_type`, `camera_title` dan `available`.
- `GET /api/cameras/{slug}` mengambil detail kamera, termasuk `stream_url`.
- Frontend memutar `GET /api/cameras/{slug}/tracking.mjpeg` dengan `source` dari entri katalog untuk live tracking; video menampilkan kotak deteksi, kelas, confidence, dan ID objek.
- `GET /api/cameras/{slug}/stats` mengembalikan jumlah objek terlihat, total lintasan sesi terakhir, status worker, dan poligon area hitung.
- `PUT /api/cameras/{slug}/region?source=jogjakota` dengan body `{"points":[{"x":0.2,"y":0.8},{"x":0.5,"y":0.2},{"x":0.8,"y":0.8}]}` menyimpan 3–64 titik berurutan. Koordinat relatif terhadap gambar (0–1); titik terakhir terhubung kembali ke titik pertama. Area kotak lama dibaca sebagai empat titik.
- Aplikasi memiliki halaman **Live** untuk memilih koridor, serta **Pemantauan** untuk penghitungan semua koridor yang memiliki sumber saat sesi dibuat.
- `POST /api/monitoring` memulai sesi penghitungan seluruh kamera; `DELETE /api/monitoring` menghentikan sesi aktif.
- Sesi mulai menghitung setelah semua kamera peserta menghasilkan frame dan inferensi terbaru. Jika satu kamera bermasalah atau frame-nya lebih dari 6 detik, seluruh hitungan dijeda sampai semua kamera peserta siap lagi.
- `GET /api/monitoring/sessions` mengembalikan daftar history sesi; pilih `batch_id` lewat `GET /api/monitoring?batch_id=...` untuk melihat hasil per kamera pada sesi tersebut.
- Waktu mulai sesi dicatat saat semua kamera siap; waktu disimpan dalam UTC dan ditampilkan sebagai hari, tanggal, serta rentang jam **WIB**. History juga menyimpan durasi jeda. Setiap Record–Stop membuat sesi baru; memilih sesi lama tidak menghentikan sesi yang sedang aktif.
- Worker kamera berjalan di backend walaupun feed tidak dibuka atau browser ditutup, sampai sesi dihentikan. Tombol Record menyimpan data hitungan, bukan file video.
- `GET /api/streams/{slug}/index.m3u8` tetap tersedia sebagai relay HLS tanpa anotasi.
- `GET /api/cameras/{slug}/detections?conf=0.25` mengambil satu frame terbaru dari kamera dan mengembalikan deteksi YOLO dalam JSON. `conf` menerima nilai 0–1; jumlah objek berlaku untuk frame itu saja, bukan hitungan kendaraan unik.

Klik **Atur area hitung** lalu **Gambar ulang** untuk mengetuk titik di sepanjang tepian jalan. Geser titik untuk mengoreksi bentuk atau ketuk sisi untuk menyisipkan titik. **Simpan area** menerapkan perubahan untuk kamera dan sumber tersebut; **Batal** mempertahankan area sebelumnya. Deteksi tetap berjalan pada seluruh frame. Saat sesi menghitung, kendaraan dihitung sekali per ID saat titik bawah-tengah kotak kendaraan bergerak dari luar ke dalam poligon.

Sesi dan event lintasan disimpan di SQLite `backend/traffic.sqlite3` (diabaikan Git). Record berlanjut di backend saat browser ditutup dan berhenti hanya saat tombol **Stop semua** digunakan. Jika proses backend mati, sesi aktif ditandai `interrupted` saat startup berikutnya; histori yang sudah ditulis tetap tersimpan. Ini hitungan per lintasan kamera, bukan pengenalan kendaraan lintas kamera atau antar-sesi.

ID CCTV Pemkot berasal dari [katalog Kota Yogyakarta](https://cctv.jogjakota.go.id/home/getdata). ID tersebut dipisahkan dari slug jalan agar riwayat koridor tidak bergantung pada nama tampilan kamera.

Backend menjalankan ONNX YOLO26n di `backend/models/indotraffic_yolo26n.onnx` dengan ONNX Runtime CPU. Checkpoint training ada di `backend/models/indotraffic_yolo26n.pt`. Model ini dilatih pada dataset IndoTraffic, jadi evaluasi dengan rekaman Jogja tetap diperlukan sebelum mengandalkan hasilnya untuk seluruh kamera.

Contoh:

```bash
curl 'http://localhost:8000/api/cameras/jalan-tugu/detections?conf=0.3'
```

Untuk mengganti pilihan kamera, gunakan `slug` dari katalog pada `CAMERA_ROUTES`, lalu sesuaikan label arah asal dan arah menuju kota.

## Batasan

Relay menerima stream HTTPS dari host `cctv.jogjaprov.go.id` dan fallback HLS `cctvjss.jogjakota.go.id`. Server CCTV atau jaringan sumber yang berubah dapat menyebabkan stream gagal. Stream publik ini direlay ke klien aplikasi; pastikan penggunaan dan distribusi ulang sesuai ketentuan pemilik feed.
