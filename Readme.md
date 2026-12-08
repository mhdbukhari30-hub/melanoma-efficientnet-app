# Klasifikasi Kanker Kulit Melanoma pada Citra Dermoskopi Menggunakan Arsitektur EfficientNet

Aplikasi berbasis web untuk melakukan klasifikasi citra lesi kulit (**Benign / Jinak** vs **Malignant / Melanoma**) menggunakan metode *Transfer Learning* dengan arsitektur **EfficientNetB0**. Aplikasi ini dilengkapi dengan lapisan validasi semantik (*CLIP Domain Guard*) untuk menyaring citra non-kulit dan mendeteksi kondisi kulit normal.

## Arsitektur & Performa Model
- **Arsitektur Utama:** EfficientNetB0 (`include_top=False`, bobot awal ImageNet) + GlobalAveragePooling2D + Dropout (0.3) + Dense Sigmoid.
- **Dataset:** 10.605 citra dermoskopi (9.605 data latih & validasi, 1.000 data uji).
- **Akurasi Validasi Terbaik:** 90,79% (Epoch 9)
- **Akurasi Data Uji (Test Set):** 89,50%
- **F1-Score:** 0,90 (Benign) | 0,89 (Malignant)

## Struktur Repository
- `app.py` — Kode utama aplikasi antarmuka web berbasis Gradio.
- `best_efficientnet_melanoma.keras` — Bobot model EfficientNetB0 hasil pelatihan.
- `melanoma.ipynb` — Notebook Google Colab berisi tahapan *preprocessing*, *training*, dan evaluasi model (*Confusion Matrix*).
- `requirements.txt` — Daftar pustaka Python yang dibutuhkan untuk menjalankan aplikasi.

## Cara Menjalankan Aplikasi Secara Lokal
1. Clone repository ini:
   ```bash
   git clone [https://github.com/USERNAME_KAMU/melanoma-efficientnet-app.git](https://github.com/mhdbukhari30-hub/melanoma-efficientnet-app.git)
   cd melanoma-efficientnet-app