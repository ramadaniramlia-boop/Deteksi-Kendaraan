UHO TRAFFIC ANALYTICS V2
========================
Panduan Windows / VS Code

PENTING
- Gunakan video ASLI (IMG_7313 (1).MOV atau video asli lainnya), bukan hasil.mp4
  versi 1. Detail yang sudah dipixelate di versi 1 tidak dapat dipulihkan
  dengan pasti. V2 tidak melakukan pixelation seluruh frame.
- Model best.pt Anda sudah disertakan tanpa perubahan. Tidak perlu training
  ulang, running notebook Colab, atau mengunduh bobot YOLO kembali.
- Dua model tambahan sudah disertakan: YuNet untuk wajah dan YOLOv8n ONNX
  untuk plat. Mereka hanya memengaruhi video visual, bukan metrik penelitian.

INSTALASI PALING MUDAH
1. Tutup aplikasi versi lama (Ctrl+C pada terminal).
2. Ekstrak ZIP ke folder baru; jangan campurkan app.py lama.
3. Buka folder yang benar-benar berisi app.py, requirements.txt, dan models.
4. Klik dua kali PASANG_V2.bat. Internet diperlukan untuk library Python,
   bukan untuk file model. Installer memakai Python 3.11 atau 3.12, membuat
   .venv lokal, memasang PyTorch CPU dan library versi kompatibel, serta
   menjalankan uji awal. Jangan tutup sampai tertulis INSTALASI SELESAI.
5. Klik JALANKAN_V2.bat; buka http://localhost:8501.
   Alternatif VS Code: .\.venv\Scripts\python.exe -m streamlit run app.py
   --server.address localhost (ketik dalam satu baris).
6. Untuk pengguna GPU NVIDIA: installer standar memilih CPU. Jika sudah
   mempunyai pasangan PyTorch 2.6 + torchvision 0.21 dengan CUDA, versi
   wheel CUDA tersebut bisa digunakan; aplikasi memilih CUDA otomatis
   jika torch.cuda.is_available(). Model privasi tetap CPU. Ikuti
   instruksi instalasi PyTorch resmi sesuai driver, jika diperlukan:
   https://pytorch.org/get-started/previous-versions/

PENGGUNAAN
- Analisis Video > unggah video asli > Cuplikan 10 detik (cek blur).
  Periksa ketajaman, posisi garis, dan apakah wajah/plat sudah tersamarkan.
- Setelah yakin, ulangi dengan Seluruh video, atau Segmen uji penelitian
  3451–6273 jika input merupakan video asli yang sama dengan penelitian.
- Pilih pemindaian tambahan (default aktif) untuk membantu mendeteksi wajah
  atau plat pada kendaraan yang tidak dideteksi model penelitian. Ini lebih
  lambat; matikan untuk hanya memindai kendaraan terdeteksi, namun cakupan
  anonimisasi dapat menurun.
- Kualitas CRF 17 menghasilkan MP4 H.264 kualitas tinggi. Resolusi sumber
  dan FPS rata-rata dipertahankan, bukan upscale; encoding tetap lossy.
  Video sengaja tanpa audio. Pratinjau layar bisa lebih kecil dari file.
- Semua blur dibatasi pada region deteksi (plus margin kecil), bukan badan
  kendaraan/jalan/langit. Tidak dilakukan OCR atau pengenalan identitas.
  Wajah dan plat jauh/kecil, tertutup helm, gelap, atau tidak terlihat bisa
  terlewat. Deteksi salah juga mungkin. Jangan anggap hasil anonim penuh.
  Periksa sebelum membagikan / menampilkan video; log mencatat region, bukan
  jumlah unik individu. Tidak ada pemulihan wajah dari video versi lama.
- Ekspor MP4, counting, tracking, deteksi dan log blur CSV dari menu
  Analisis. Dashboard menampilkan data nyata setelah proses selesai.
- Evaluasi MOT > unggah gt.txt yang berasal dari video dan frame yang sama.
  GT memiliki kolom frame,id,x,y,w,h,confidence,class_id,visibility.
  ID kelas: 1 Motor, 2 Mobil. Hasil uji cuplikan/full bukan hasil uji temporal
  skripsi. MOTA bisa negatif; IDF1, IDSW, precision/recall/F1 dan akurasi jumlah
  dihitung berdasarkan GT yang diunggah. Akurasi jumlah berbeda dengan akurasi
  event individual; nilai N/A berarti denominator nol.
- Hasil lokal berada dalam folder temp dan tersedia selama sesi. Unduh
  file hasil sebelum menutup app; tombol Hapus hasil sesi menghapus folder
  hasil lokal, analisis baru mengganti hasil sebelumnya setelah berhasil.
  Bila aplikasi dihentikan paksa, folder temp uho_v2_ mungkin perlu dibersihkan.

KONFLIK NUMPY / PYARROW
V1 hanya mengunci NumPy dan tidak mengunci PyArrow. Versi terbaru PyArrow
pada komputer Anda meminta NumPy 2. V2 memakai NumPy==1.26.4, PyArrow==17.0.0,
Streamlit==1.41.1, OpenCV==4.11.0.86, pandas==2.2.3 dan versi lain yang dikunci.
Jangan menjalankan pip install -U numpy atau pyarrow secara terpisah.
Jika ingin memperbaiki env lama, gunakan pip install -r requirements.txt
dari V2 dengan python env lama (bukan Python base). Namun opsi bersih dari
PASANG_V2.bat lebih disarankan.

VALIDASI
Uji pada Python 3.12 Linux: impor NumPy/PyArrow kompatibel, pip check,
model best.pt berhasil dimuat (Motor/Mobil), YuNet + ONNX berhasil berjalan,
uji ROI memastikan piksel di luar kotak blur tidak berubah sebelum encoding
dan overlay, evaluasi sintetis MOTA/IDF1/IDSW, MP4 H.264 native resolution, dan
pipeline YOLO + ByteTrack + blur + encoding pada cuplikan 3 frame dari hasil
video lama yang sudah kabur. Menu Streamlit diuji dengan AppTest,
termasuk hasil dan ekspor. Browser Chromium juga berhasil membuka menu, mengunggah
cuplikan, menjalankan pipeline, dan mengunduh video H.264. Model wajah dan plat
berhasil mendeteksi objek pada foto uji publik terpisah. Belum dievaluasi end-to-end dari video asli dan
GT asli; Windows dan GPU pengguna juga belum diuji langsung.

File penting: app.py (UI), pipeline.py (inferensi/ekspor), privacy.py
(anonimisasi), engine.py (counting/MOT), evaluation.py (evaluasi).
