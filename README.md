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

## Analisis HAR

`cctv.jogjaprov.go.id.har` berisi 51 request. Katalog `GET /api/v1/location-pins` mengembalikan 601 kamera CCTV dari delapan kelompok pengelola. Detail kamera menyediakan `stream_url`, yang pada kamera sampel adalah:

```text
https://cctv.jogjaprov.go.id/cctv-proxy/atcs-kota/streams/SimpangGondomananSelatan.stream.m3u8
```

Playlist berisi segmen MPEG-TS `.ts` berdurasi sekitar dua detik. Rata-rata ukuran 16 segmen yang terekam sekitar 686 KB, setara perkiraan bitrate 2,74 Mbps. HAR hanya merekam playback Simpang Gondomanan view Selatan; kamera lain tercatat pada katalog, tetapi belum terverifikasi stream-nya. Beberapa request Pusher gagal DNS, namun bukan bagian dari jalur video HLS. Endpoint katalog/detail/playlist yang diperiksa tidak memakai cookie maupun Authorization.

## Menjalankan dari root

Python 3.9+ dan Node.js/npm diperlukan. Dari root project:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
npm --prefix frontend install
python run.py
```

Buka `http://localhost:8000`. Frontend dan API berjalan pada origin/port yang sama; endpoint API diawali `/api` dan Swagger tersedia di `http://localhost:8000/api/docs`. `python run.py` membangun frontend terlebih dahulu, lalu menjalankan server.

## Jalur YOLO berikutnya

Saat inferensi dibutuhkan, tambahkan decoder frame Python yang membaca sumber HLS, jalankan model YOLO pada sampling frame, lalu kirim hasil deteksi ke UI (misalnya melalui WebSocket). Relay saat ini tidak melakukan decode atau re-encode, jadi tidak memakai CPU/GPU untuk model.

## Batasan

Relay hanya menerima stream HTTPS dari host dan direktori CCTV Jogja yang ditemukan di HAR. Server CCTV atau jaringan sumber yang berubah dapat menyebabkan stream gagal. Stream publik ini direlay ke klien aplikasi; pastikan penggunaan dan distribusi ulang sesuai ketentuan pemilik feed.
