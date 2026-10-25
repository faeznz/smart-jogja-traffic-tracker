# Pantau Jogja CCTV

Aplikasi lokal untuk memilih dari enam feed CCTV jalur masuk Kota Yogyakarta berdasarkan arah mata angin, merelay stream HLS ke browser, dan menjalankan deteksi objek per frame dengan YOLO26n. Backend FastAPI memakai Python; frontend React + Vite.

## Kamera pilihan

| Arah asal | Kamera | Arah menuju kota |
|---|---|---|
| Utara | Simpang Monjali view Selatan | Selatan |
| Timur | Pos Polisi Janti arah Barat | Barat |
| Barat | Simpang Gamping arah Timur | Timur |
| Selatan | Simpang Wojo | Utara |
| Barat daya | Simpang Dongkelan | Timur laut |
| Tenggara | Simpang Giwangan | Barat laut |

Label arah menyatakan koridor kendaraan menuju pusat kota, bukan jaminan lajur yang terlihat pada gambar. Katalog sumber tetap berisi sekitar 600 kamera; API aplikasi hanya menampilkan enam pilihan di atas.

## Instalasi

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

- `GET /api/cameras` mengambil katalog sumber dan menyaring kamera berdasarkan `CAMERA_ROUTES` di `backend/main.py`.
- `GET /api/cameras/{slug}` mengambil detail kamera, termasuk `stream_url`.
- Frontend memutar `GET /api/cameras/{slug}/tracking.mjpeg?source=jogjaprov` untuk live tracking; video menampilkan kotak deteksi, kelas, confidence, dan ID objek.
- `GET /api/cameras/{slug}/stats` mengembalikan jumlah objek terlihat, total lintasan sesi terakhir, status worker, dan kotak hitung.
- `PUT /api/cameras/{slug}/region?source=jogjaprov` dengan body `{"x":0.2,"y":0.25,"width":0.6,"height":0.5}` menyimpan kotak ternormalisasi untuk kamera dan sumber tersebut.
- Aplikasi memiliki halaman **Live** untuk melihat stream dan memilih kamera, serta halaman **Pemantauan** untuk penghitungan semua enam kamera dalam satu sesi.
- `POST /api/monitoring` memulai sesi penghitungan seluruh kamera; `DELETE /api/monitoring` menghentikan sesi aktif.
- Sesi mulai menghitung setelah keenam kamera menghasilkan frame dan inferensi terbaru. Jika satu kamera bermasalah atau frame-nya lebih dari 6 detik, seluruh hitungan dijeda sampai semua kamera siap lagi; sesi dan total yang sama dilanjutkan.
- `GET /api/monitoring/sessions` mengembalikan daftar history sesi; pilih `batch_id` lewat `GET /api/monitoring?batch_id=...` untuk melihat hasil per kamera pada sesi tersebut.
- Waktu mulai sesi dicatat saat semua kamera siap; waktu disimpan dalam UTC dan ditampilkan sebagai hari, tanggal, serta rentang jam **WIB**. History juga menyimpan durasi jeda. Setiap Record–Stop membuat sesi baru; memilih sesi lama tidak menghentikan sesi yang sedang aktif.
- Worker kamera berjalan di backend walaupun feed tidak dibuka atau browser ditutup, sampai sesi dihentikan. Tombol Record menyimpan data hitungan, bukan file video.
- `GET /api/streams/{slug}/index.m3u8` tetap tersedia sebagai relay HLS tanpa anotasi.
- `GET /api/cameras/{slug}/detections?conf=0.25` mengambil satu frame terbaru dari kamera dan mengembalikan deteksi YOLO dalam JSON. `conf` menerima nilai 0–1; jumlah objek berlaku untuk frame itu saja, bukan hitungan kendaraan unik.

Live tracking memproses hingga sekitar 5 frame/detik pada CPU. Panel di bawah video menampilkan objek per kelas yang sedang terlihat dan jumlah lintasan per kelas pada sesi terakhir. Klik **Atur kotak**, tarik area kosong untuk menggambar kotak, tarik bagian dalam untuk memindahkannya, atau tarik sudut untuk mengubah ukuran; **Simpan area** menyimpan pilihan dan **Batal** mengembalikan area sebelumnya. Total kendaraan hanya menjumlah bus, mobil penumpang, sepeda motor, dan truk; pejalan kaki/unmotorized ditampilkan terpisah. Kendaraan dihitung sekali per ID saat titik bawah-tengah bounding box bergerak dari luar masuk ke dalam kotak.

Sesi dan event lintasan disimpan di SQLite `backend/traffic.sqlite3` (diabaikan Git). Record berlanjut di backend saat browser ditutup dan berhenti hanya saat tombol **Stop semua** digunakan. Jika proses backend mati, sesi aktif ditandai `interrupted` saat startup berikutnya; histori yang sudah ditulis tetap tersimpan. Ini hitungan per lintasan kamera, bukan pengenalan kendaraan lintas kamera atau antar-sesi.

Jika API atau stream `cctv.jogjaprov.go.id` gagal, backend mencoba katalog `cctv.jogjakota.go.id/home/getdata` dan stream HLS `cctvjss.jogjakota.go.id`. Enam slug arah masuk tetap dipakai, dengan kamera cadangan: Mirota, APMD, Wirobrajan, Jogokariyan, Patangpuluhan, dan Tegalgendu. Respons kamera menyertakan `source` (`jogjaprov` atau `jogjakota`); pilihan sumber diteruskan ke playlist/segmen dan kegagalan sumber utama diingat selama lima menit agar pemutar tidak mengulang timeout pada setiap segmen.

Backend menjalankan ONNX YOLO26n di `backend/models/indotraffic_yolo26n.onnx` dengan ONNX Runtime CPU. Checkpoint training ada di `backend/models/indotraffic_yolo26n.pt`. Model ini dilatih pada dataset IndoTraffic, jadi evaluasi dengan rekaman Jogja tetap diperlukan sebelum mengandalkan hasilnya untuk seluruh kamera.

Contoh:

```bash
curl 'http://localhost:8000/api/cameras/simpang-monjali-view-selatan/detections?conf=0.3'
```

Untuk mengganti pilihan kamera, gunakan `slug` dari katalog pada `CAMERA_ROUTES`, lalu sesuaikan label arah asal dan arah menuju kota.

## Batasan

Relay menerima stream HTTPS dari host `cctv.jogjaprov.go.id` dan fallback HLS `cctvjss.jogjakota.go.id`. Server CCTV atau jaringan sumber yang berubah dapat menyebabkan stream gagal. Stream publik ini direlay ke klien aplikasi; pastikan penggunaan dan distribusi ulang sesuai ketentuan pemilik feed.
