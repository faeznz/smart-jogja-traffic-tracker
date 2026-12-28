# Pantau Jogja CCTV

Aplikasi lokal untuk melihat CCTV pada 18 titik koridor jalan Yogyakarta dan menghitung kendaraan dengan YOLO26s 960. Backend FastAPI memakai Python; frontend React + Vite.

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

Setiap push ke branch `main` membangun image `:latest` di GitHub Container Registry. Tag Git `v*` menandai versi source; kedua perintah di bawah tetap memakai image `:latest`. Docker otomatis memilih varian `linux/amd64` (CPU dan CUDA NVIDIA) atau `linux/arm64` (CPU).

#### Tanpa CUDA (CPU)

```bash
docker run -d --pull=always --name arus-jogja \
  -e TRAFFIC_INFERENCE_DEVICE=cpu \
  -p 127.0.0.1:8000:8000 \
  -v arus-data:/data \
  ghcr.io/faeznz/smart-jogja-traffic-tracker:latest
```

#### Dengan CUDA (GPU NVIDIA)

Untuk host Linux x86-64, siapkan driver NVIDIA yang kompatibel dengan CUDA 12 dan NVIDIA Container Toolkit.

```bash
docker run -d --pull=always --name arus-jogja \
  --gpus all \
  -e TRAFFIC_INFERENCE_DEVICE=cuda \
  -p 127.0.0.1:8000:8000 \
  -v arus-data:/data \
  ghcr.io/faeznz/smart-jogja-traffic-tracker:latest
```

Buka `http://localhost:8000`. Pilih salah satu perintah. Keduanya menyimpan SQLite di volume `arus-data`; untuk [memakai PostgreSQL Cloud](#postgresql-opsional), ganti `-v arus-data:/data` dengan `--env-file .env.postgres`.

Di Docker Linux, `TRAFFIC_INFERENCE_DEVICE` menerima `auto` (default), `cuda` (mencoba CUDA, lalu memakai CPU jika gagal), atau `cpu` (tidak mencoba akselerator). Variabel ini juga bisa ditaruh di `.env.postgres`, tetapi tidak menggantikan `--gpus all`. Untuk memastikan CUDA aktif, lihat indikator **Mode GPU** atau cari `Provider inferensi ONNX: CUDAExecutionProvider` di `docker logs arus-jogja`. CUDA hanya dipakai untuk inferensi YOLO, bukan decoding stream.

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

### GPU Apple Silicon (Core ML)

Jalankan aplikasi langsung di macOS, bukan di Docker. ONNX Runtime macOS memilih Core ML otomatis jika tersedia, setelah CUDA dan sebelum CPU. Untuk memilih Core ML secara eksplisit:

```bash
TRAFFIC_INFERENCE_DEVICE=coreml python run.py
```

Backend memilih opsi `CPUAndGPU`: Core ML dapat memakai GPU Apple, dan operasi yang tidak didukung dapat tetap berjalan di CPU. Cek `Provider inferensi ONNX: CoreMLExecutionProvider` pada log startup atau arahkan kursor ke indikator **Mode GPU**. Persentase GPU Apple tetap `—` karena pembacaan penggunaan GPU saat ini hanya mendukung NVIDIA. Jika Core ML gagal dimuat, aplikasi kembali ke CPU; gunakan `TRAFFIC_INFERENCE_DEVICE=cpu` untuk melewati percobaan akselerasi.

### PostgreSQL (opsional)

Set `TRAFFIC_DATABASE_URL` ke koneksi PostgreSQL sebelum menjalankan backend. Simpan kredensial di file env yang hanya dapat dibaca pengguna layanan; jangan commit ke Git. Untuk server jarak jauh, gunakan TLS dengan `sslmode=verify-full` dan sertifikat yang dipercaya (`sslrootcert`). Tanpa `TRAFFIC_DATABASE_URL`, backend tetap memakai SQLite (`TRAFFIC_DB_PATH` dapat mengubah lokasinya).

#### Jalankan image GHCR dari perangkat lain

Image menyertakan **sertifikat publik** PostgreSQL di `/run/secrets/postgres_ca`, tetapi tidak menyertakan password. Perangkat baru hanya perlu Docker dan `.env.postgres`. Ambil file ini lewat SSH jika perangkat punya akses admin, atau salin file tersebut lewat transfer privat dari perangkat yang sudah punya:

```bash
(umask 077; set -C; ssh ubuntu@43.133.154.211 'sudo -n cat /etc/arus-jogja/app-remote.env' > .env.postgres)
```

Contoh memakai PostgreSQL Cloud dengan CPU:

```bash
docker run -d --pull=always --name arus-jogja \
  -e TRAFFIC_INFERENCE_DEVICE=cpu \
  -p 127.0.0.1:8000:8000 \
  --env-file .env.postgres \
  ghcr.io/faeznz/smart-jogja-traffic-tracker:latest
```

Aplikasi di `http://localhost:8000` langsung memakai PostgreSQL di `43.133.154.211:55432`. Tidak perlu clone repo atau mount sertifikat. Jika sertifikat server diganti, perbarui `backend/certs/arus-jogja-postgres.crt`, terbitkan image baru, lalu buat ulang container dengan image itu.

Panel di kanan atas menampilkan CPU, RAM, penggunaan tertinggi di antara GPU NVIDIA yang terlihat, mode inferensi aktif, dan lokasi database. Jika GPU tidak terdeteksi atau NVML tidak tersedia, penggunaan GPU ditampilkan sebagai `—`. Di Docker, NVML biasanya tersedia lewat kapabilitas NVIDIA `utility` bawaan.

Label **DB Lokal** berarti SQLite atau PostgreSQL via loopback/Unix socket. PostgreSQL dengan alamat non-loopback ditampilkan sebagai **DB Cloud**. Jika topologi jaringan membuat label itu kurang tepat, set `TRAFFIC_DATABASE_LOCATION=local` atau `cloud` untuk koneksi PostgreSQL.

#### Jalankan dari source

Untuk Docker Compose, simpan `.env.postgres` di root project dan jalankan `docker compose up --build -d`. Jika port aplikasi sudah dipakai, jalankan `TRAFFIC_HTTP_PORT=8001 docker compose up --build -d`.

Untuk menjalankan `python run.py` tanpa Docker, gunakan sertifikat yang sudah ada di repo:

```bash
connection=$(sed -n 's/^TRAFFIC_DATABASE_URL=//p' .env.postgres)
export TRAFFIC_DATABASE_URL="${connection%%&sslrootcert=*}"
export PGSSLROOTCERT="$PWD/backend/certs/arus-jogja-postgres.crt"
python run.py
```

Jalankan hanya satu instance backend per database pemantauan. Startup backend menandai sesi yang masih aktif sebagai `interrupted`, jadi gunakan SQLite lokal atau database terpisah untuk dev jika aplikasi utama tetap berjalan.

#### Salin konfigurasi dari SQLite

Untuk menyalin konfigurasi kalibrasi dan area deteksi ke database PostgreSQL baru, jalankan ini **sebelum** startup pertama backend pada database tujuan:

```bash
python -m backend.migrate_settings backend/traffic.sqlite3
```

Perintah memakai `TRAFFIC_DATABASE_URL`, membuat tabel yang diperlukan, dan tidak mengubah SQLite. Perintah tidak menyalin riwayat pemantauan. Jika konfigurasi tujuan sudah sama, perintah bisa dijalankan lagi; jika berbeda, perintah berhenti tanpa menimpa data.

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
- Tayangan satu kamera memakai `GET /api/cameras/{slug}/tracking.mjpeg`. Grid **Pemantauan** memakai satu stream SSE (`GET /api/camera-grid/stream`) untuk mengirim frame semua kamera, agar tidak menghabiskan koneksi HTTP/1.1 per kamera.
- `GET /api/cameras/{slug}/stats` mengembalikan jumlah objek terlihat di seluruh gambar, total sesi terakhir, dan status worker.
- `PUT /api/cameras/{slug}/region?source=jogjakota` menyimpan poligon area deteksi per ruas dan sumber kamera. Tombol **Atur area deteksi** tersedia di tayangan kamera.
- Halaman **Pemantauan** memulai perekaman setelah semua kamera yang tersedia memiliki arah hitung dan area deteksi. Jika ada yang belum siap, peringatan menyebutkan nama ruasnya.
- `POST /api/monitoring` memulai sesi penghitungan seluruh kamera; `DELETE /api/monitoring` menghentikan sesi aktif.
- Sesi mulai menghitung setelah semua kamera peserta menghasilkan frame dan inferensi terbaru. Jika satu kamera bermasalah atau frame-nya lebih dari 6 detik, seluruh hitungan dijeda sampai semua kamera peserta siap lagi.
- `GET /api/monitoring/sessions` mengembalikan daftar history sesi; pilih `batch_id` lewat `GET /api/monitoring?batch_id=...` untuk melihat hasil per kamera pada sesi tersebut.
- Waktu mulai sesi dicatat saat semua kamera siap; waktu disimpan dalam UTC dan ditampilkan sebagai hari, tanggal, serta rentang jam **WIB**. History juga menyimpan durasi jeda. Setiap Record–Stop membuat sesi baru; memilih sesi lama tidak menghentikan sesi yang sedang aktif.
- Worker kamera berjalan di backend walaupun feed tidak dibuka atau browser ditutup, sampai sesi dihentikan. Tombol Record menyimpan data hitungan, bukan file video.
- `GET /api/streams/{slug}/index.m3u8` tetap tersedia sebagai relay HLS tanpa anotasi.
- `GET /api/cameras/{slug}/detections?conf=0.25` mengambil satu frame terbaru dari kamera dan mengembalikan deteksi YOLO dalam JSON. `conf` menerima nilai 0–1; jumlah objek berlaku untuk frame itu saja, bukan hitungan kendaraan unik.

Pilih sumber dan arah pada tab **Config**, lalu buka tayangan kamera dan tandai poligon **Atur area deteksi**. Kendaraan bermotor hanya dihitung jika titik bawah-tengah kotaknya berada di dalam area dan bergerak konsisten sesuai arah pilihan. Setiap ID pelacakan dihitung sekali per sesi kamera. Sesi menyimpan area dan arah yang berlaku saat dimulai.

Live view menampilkan kotak di dalam area saja. Kendaraan yang cocok dengan arah hitung ditandai hijau dan masuk jumlah searah. Jika sesi pemantauan sedang berjalan, live view memakai area dan arah sesi itu.

Sesi dan event lintasan disimpan di database yang dipilih (default: SQLite `backend/traffic.sqlite3`, diabaikan Git). Record berlanjut di backend saat browser ditutup dan berhenti hanya saat tombol **Stop semua** digunakan. Jika proses backend mati, sesi aktif ditandai `interrupted` saat startup berikutnya; histori yang sudah ditulis tetap tersimpan. Ini hitungan per lintasan kamera, bukan pengenalan kendaraan lintas kamera atau antar-sesi.

ID CCTV Pemkot berasal dari [katalog Kota Yogyakarta](https://cctv.jogjakota.go.id/home/getdata). ID tersebut dipisahkan dari slug jalan agar riwayat koridor tidak bergantung pada nama tampilan kamera.

Backend dan image Docker memakai `backend/models/indotraffic_yolo26s_960.onnx`, hasil ekspor `v2/candidate.onnx` dari [eksperimen IndoTraffic V2 E4 di Kaggle](https://www.kaggle.com/code/zulfanfaizunn/indotraffic-v2-yolo26-balanced-3-classes/output). YOLO26s menerima masukan 960 × 960. Urutan kelas API: `0` Sepeda Motor, `1` Mobil, `2` Kendaraan Berat (bus/truk). Untuk memperbarui instalasi dari source, hentikan sesi aktif lalu jalankan ulang `python run.py` atau bangun ulang image Docker. Uji kapasitas perangkat dengan jumlah kamera bertahap karena waktu pemrosesan dapat meningkat.

Contoh:

```bash
curl 'http://localhost:8000/api/cameras/jalan-tugu/detections?conf=0.3'
```

Untuk mengganti pilihan kamera, gunakan `slug` dari katalog pada `CAMERA_ROUTES`, lalu sesuaikan label arah asal dan arah menuju kota.

## Analisis derajat kejenuhan dan ruas alternatif

Pada halaman **Pemantauan**, lihat **Derajat kejenuhan ruas** saat sesi menghitung atau setelah sesi dihentikan. API pendukungnya `GET /api/monitoring/sessions/{batch_id}/analysis` dan tersedia di `/api/docs`. DJ merupakan estimasi berdasarkan rata-rata durasi aktif sesi; durasi jeda dikeluarkan. Sesi dijeda, sesi terlalu singkat, sesi lama tanpa catatan ROI, dan sampel yang tidak cocok dengan kalibrasi tidak diberi nilai DJ.

Di **Config**, pilih ruas, sumber kamera, dan arah pada gambar. Untuk hitung kendaraan saja, parameter DJ boleh dikosongkan semua. Untuk menghitung DJ dan mencari rute, isi seluruh parameter DJ untuk cakupan arah dan lajur yang benar-benar terlihat di kamera. Pengaturan tersimpan di database dan berlaku mulai sesi berikutnya tanpa restart. Sesi historis tidak dihitung ulang memakai konfigurasi baru.

Jika sudah memiliki JSON lama, jalankan backend dengan `TRAFFIC_ANALYSIS_CONFIG` menunjuk file tersebut pada startup migrasi pertama (untuk Docker, mount file dan teruskan variabelnya). Impor hanya dilakukan saat database belum memiliki pengaturan; setelah itu database menjadi sumber utama. Bentuk terluarnya `{"minimum_active_seconds": 900, "roads": {}}`. Isi `roads` dengan key slug dari `CAMERA_ROUTES`. Setiap ruas memerlukan:

- `source`: `jogjakota` atau `jogjaprov`.
- `direction`: arah pada gambar (`kiri_ke_kanan`, `kanan_ke_kiri`, `atas_ke_bawah`, `bawah_ke_atas`). Jika konfigurasi lama memakai arah diagonal, pilih ulang salah satu dari empat arah sebelum memulai sesi baru.
- `capacity_smp_hour`: kapasitas dalam SMP/jam pada arah dan lajur yang sama; `factors`: faktor SMP untuk `Sepeda Motor`, `Mobil`, dan `Kendaraan Berat`; `reference`: sumber kalibrasi atau acuan PKJI.

Riwayat menampilkan bus dan truk sebagai satu kelompok, tetapi perhitungan DJ historis tetap memakai faktor asli sesi. Untuk sesi baru, faktor bus dan truk lama yang sama otomatis dipakai sebagai faktor gabungan. Jika berbeda, penghitungan kendaraan tetap berjalan tanpa DJ pada ruas itu sampai Anda menyimpan faktor gabungan di **Config > Parameter** dan memulai sesi baru.

Jika DJ di atas 0,85, aplikasi mencari ruas pada kelompok arah koridor yang sama (Barat, Utara, Timur, atau Selatan). Di antara ruas yang terukur pada sesi yang sama dan memiliki DJ paling tinggi 0,85, dipilih ruas dengan jarak garis lurus antarkamera terpendek. Jika jaraknya sama, dipilih DJ yang lebih rendah. Koordinat disimpan saat sesi dimulai. Jika tidak ada kandidat di kelompok yang sama atau koordinat sesi tidak tersedia, respons mengembalikan `nearby_alternative: null`. Petugas perlu memeriksa akses jalan sebelum memakai saran pengalihan.

### Uji pelacak ByteTrack

IoU tetap menjadi pelacak bawaan. Untuk menguji ByteTrack secara lokal, pasang dependensi opsional (`python -m pip install 'supervision==0.25.1' 'opencv-python<5'`) dan jalankan `TRAFFIC_TRACKER=bytetrack python run.py`. Bandingkan keduanya dengan hitungan manual per kelas pada rekaman dan arah yang sama sebelum memilih pelacak untuk penggunaan lapangan.

## Batasan

Relay menerima stream HTTPS dari host `cctv.jogjaprov.go.id` dan fallback HLS `cctvjss.jogjakota.go.id`. Server CCTV atau jaringan sumber yang berubah dapat menyebabkan stream gagal. Stream publik ini direlay ke klien aplikasi; pastikan penggunaan dan distribusi ulang sesuai ketentuan pemilik feed.
