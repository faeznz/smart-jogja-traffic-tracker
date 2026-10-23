# Pantau Jogja CCTV

Aplikasi lokal untuk memilih dari enam feed CCTV jalur masuk Kota Yogyakarta berdasarkan arah mata angin dan merelay satu stream HLS ke browser. Backend FastAPI memakai Python; frontend React + Vite. Belum menjalankan inferensi YOLO.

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
- Frontend memutar `GET /api/streams/{slug}/index.m3u8`. Backend meneruskan playlist dan segmen video dari sumber agar pemutaran melalui origin aplikasi yang sama.

Untuk mengganti pilihan kamera, gunakan `slug` dari katalog pada `CAMERA_ROUTES`, lalu sesuaikan label arah asal dan arah menuju kota.

## Jalur YOLO berikutnya

Saat inferensi dibutuhkan, tambahkan decoder frame Python yang membaca sumber HLS, jalankan model YOLO pada sampling frame, lalu kirim hasil deteksi ke UI (misalnya melalui WebSocket). Relay saat ini tidak melakukan decode atau re-encode, jadi tidak memakai CPU/GPU untuk model.

## Batasan

Relay hanya menerima stream HTTPS dari host `cctv.jogjaprov.go.id` dengan path berawalan `/cctv-proxy/`. Server CCTV atau jaringan sumber yang berubah dapat menyebabkan stream gagal. Stream publik ini direlay ke klien aplikasi; pastikan penggunaan dan distribusi ulang sesuai ketentuan pemilik feed.
