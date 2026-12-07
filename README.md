# Sensor Wajah dan Plat Nomor (versi statis, jalan di browser)

Website statis: model YOLO (format ONNX) berjalan langsung di browser memakai
ONNX Runtime Web. Tidak ada server Python dan gambar tidak pernah diunggah ke mana pun.
Hosting cukup file statis, jadi bisa gratis di Vercel, Netlify, GitHub Pages, atau Hugging Face Static Space.

```
index.html      halaman web
app.js          logika: muat model, deteksi, blur, tampilan
vendor/         ONNX Runtime Web (sudah disertakan, tidak perlu CDN)
model/          taruh best.onnx di sini  <-- Anda yang menambahkan
```

---

## Langkah 1. Ekspor model ke ONNX (di Colab)

Jalankan sel ini setelah training selesai, di notebook yang sama:

```python
from ultralytics import YOLO

model = YOLO(f'{HOME}/runs/detect/train/weights/best.pt')
model.export(format='onnx', imgsz=640, opset=12, simplify=True)

from google.colab import files
files.download(f'{HOME}/runs/detect/train/weights/best.onnx')
```

Catatan:
- Jangan tambahkan `nms=True`. NMS sudah dikerjakan oleh `app.js`.
- `imgsz` boleh diganti (misalnya 512 agar lebih cepat), ukuran input dibaca otomatis dari model.
- Ukuran file sekitar 40 MB untuk YOLOv8s. Itu normal.

## Langkah 2. Taruh model di proyek

Simpan hasil unduhan sebagai **`model/best.onnx`**.

Jika kelas model Anda bukan `face` dan `plate`, atau urutannya berbeda dari `data.yaml`,
ubah bagian `CONFIG.classNames` di bagian atas `app.js`.

## Langkah 3. Coba di komputer sendiri

Browser memblokir model jika halaman dibuka dengan klik dua kali (`file://`).
Jalankan server lokal:

```bash
cd sensor-web-static
python -m http.server 8000
```

Buka http://localhost:8000, tunggu bar "Mengunduh model" selesai, lalu pilih gambar.

## Langkah 4. Deploy ke Vercel (gratis)

### Cara A. Vercel CLI (paling mudah, tanpa GitHub)
Butuh Node.js terpasang.
```bash
npm install -g vercel
cd sensor-web-static
vercel login
vercel            # jawab pertanyaan; kalau ditanya framework pilih "Other"; build command dan output directory dikosongkan
vercel --prod     # rilis ke alamat publik
```
Hasilnya alamat seperti `https://nama-proyek.vercel.app`.

### Cara B. Lewat GitHub
1. Buat repository baru di GitHub, lalu push isi folder ini dengan **git**.
   Jangan upload lewat web GitHub, karena batasnya 25 MB per file sedangkan model sekitar 40 MB.
   ```bash
   git init && git add . && git commit -m "sensor web"
   git branch -M main
   git remote add origin https://github.com/USERNAME/NAMA-REPO.git
   git push -u origin main
   ```
2. Di vercel.com pilih **Add New, lalu Project**, impor repository tersebut.
3. Framework Preset: **Other**. Kosongkan Build Command dan Output Directory. Klik **Deploy**.

Setiap `git push` berikutnya akan otomatis memperbarui situs.

### Alternatif hosting gratis lain
Karena situs ini murni statis, folder yang sama bisa diunggah ke Netlify (drag and drop folder),
GitHub Pages, Cloudflare Pages, atau Hugging Face Static Space.

---

## Cara kerja singkat
1. Gambar digambar ke canvas, lalu di-letterbox ke 640x640 (padding abu-abu 114), sama seperti Ultralytics.
2. ONNX Runtime menjalankan model, keluarannya berbentuk `[1, 4+jumlah_kelas, 8400]`.
3. Kotak difilter dengan ambang keyakinan, dikembalikan ke skala gambar asli, lalu NMS (IoU 0,7) per kelas.
4. Setiap kotak diperlebar 8 persen, lalu di-blur Gaussian dengan kernel sebanding ukuran objek.
5. Slider keyakinan, kekuatan blur, dan pilihan kelas hanya menggambar ulang hasil, tanpa menjalankan model lagi.

## Pemecahan masalah
| Gejala | Penyebab dan solusi |
|---|---|
| "File model tidak ditemukan" | `model/best.onnx` belum ada atau salah nama. Cek folder `model/`. |
| "Buka lewat server lokal" | Halaman dibuka dengan `file://`. Gunakan `python -m http.server`. |
| "Format keluaran model tidak sesuai" | Model diekspor dengan `nms=True`, atau jumlah kelas tidak sama dengan `classNames`. Ekspor ulang sesuai Langkah 1. |
| Deteksi tertukar (wajah disebut plat) | Urutan `classNames` di `app.js` berbeda dari `data.yaml`. |
| Terasa lambat | Normal di HP atau laptop lemah, karena berjalan di CPU browser. Ekspor dengan `imgsz=512`, atau pakai YOLOv8n. |
| Browser kehabisan memori di HP | Foto sangat besar. Batas sisi terpanjang diatur di `CONFIG.maxSide` (default 4096). |
| Halaman lama setelah mengganti model | Cache browser. Muat ulang paksa (Ctrl+Shift+R). |

## Catatan
- Sebagian wajah bisa terlewat (recall wajah di notebook sekitar 0,54). Turunkan ambang keyakinan
  jika ingin lebih banyak yang tersensor, dengan risiko lebih banyak deteksi salah.
- Versi yang dipakai: ONNX Runtime Web 1.31.1 (berkas di `vendor/`, lisensi MIT).
