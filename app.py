import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import torch
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Load model EfficientNetB0 & CLIP Gatekeeper
MODEL_PATH = "best_efficientnet_melanoma.keras"
best_model = tf.keras.models.load_model(MODEL_PATH)
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

KANDIDAT_LABEL = [
    # 0: Kulit Sehat
    "a close-up photo of clean healthy smooth human skin without any mole, dark spot, blemish, or rash",
    # 1-3: Lesi Kulit / Tahi Lalat (Terang, Gelap, Dermoskopi)
    "a close-up photo of smooth human skin with a distinct mole, freckle, or pigmented spot",
    "a close-up photo of dark brown or black human skin with a distinct mole or skin lesion",
    "a clinical dermoscopy image of a human skin lesion",
    # 4: Penyakit Kulit Non-Melanoma
    "a close-up photo of red human skin rash, acne, wart, HPV lesion, boil, abscess, raised crusty bump, or open wound",
    # 5-12: Domain Non-Kulit Manusia
    "a close-up macro texture of rough wrinkled animal hide, elephant skin, leather, reptile scales, or fur",
    "a photo of food, fruit, vegetable, drink, or plant",
    "a photo of an animal, bird, fish, or insect",
    "a portrait, selfie, human face, eyes, hair, or full body clothing",
    "a photo of inanimate objects, electronics, gadgets, furniture, tools, or vehicles",
    "a photo of outdoor scenery, landscape, sky, water, street, or building",
    "a screenshot, text document, chart, logo, cartoon, anime, meme, or digital illustration",
    "a close-up texture of fabric, wood, tree bark, stone, metal, plastic, paper, or wall"
]

KATEGORI_TOLAK = {
    5: "Tekstur Kulit Hewan / Kulit Kasar / Sisik / Bulu",
    6: "Makanan / Buah / Tanaman",
    7: "Hewan / Serangga",
    8: "Wajah / Selfie / Bagian Tubuh Non-Makro",
    9: "Benda Mati / Elektronik / Kendaraan / Perabotan",
    10: "Pemandangan / Bangunan / Luar Ruangan",
    11: "Teks / Screenshot / Meme / Kartun / Ilustrasi",
    12: "Tekstur Permukaan Benda (Kain / Kayu / Tembok)"
}

def validasi_gambar(pil_image):
    inputs = clip_processor(text=KANDIDAT_LABEL, images=pil_image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0].cpu().numpy()

    skor_kulit_sehat = float(probs[0])
    skor_lesi = float(probs[1] + probs[2] + probs[3])
    skor_penyakit_lain = float(probs[4])
    skor_non_kulit_total = float(np.sum(probs[5:]))
    max_non_kulit = float(np.max(probs[5:]))

    if skor_non_kulit_total > 0.25 or max_non_kulit > 0.14 or (skor_kulit_sehat + skor_lesi + skor_penyakit_lain) < 0.70:
        idx_tertinggi = int(np.argmax(probs[5:])) + 5
        return "DITOLAK", f"Objek terdeteksi sebagai '{KATEGORI_TOLAK[idx_tertinggi]}' ({skor_non_kulit_total*100:.1f}%)"

    if skor_kulit_sehat > skor_lesi and skor_kulit_sehat > 0.45:
        return "KULIT_SEHAT", f"Permukaan kulit sehat terdeteksi tanpa lesi/tahi lalat mencolok ({skor_kulit_sehat*100:.1f}%)"

    if skor_penyakit_lain > skor_lesi and skor_penyakit_lain > 0.40:
        return "PENYAKIT_LAIN", f"Terdeteksi pola iritasi/benjolan/kelainan kulit non-melanoma ({skor_penyakit_lain*100:.1f}%)"

    return "VALID_LESI", f"Citra lesi / tahi lalat tervalidasi ({skor_lesi*100:.1f}%)"

def prediksi_melanoma(image):
    if image is None:
        return None, "Silakan unggah gambar terlebih dahulu."

    img_rgb = image.convert("RGB")
    status, detail = validasi_gambar(img_rgb)

    if status == "DITOLAK":
        return (
            {"DITOLAK: Bukan Citra Kulit Manusia": 1.0},
            f"⛔ Gambar Ditolak Sistem!\nAlasan: {detail}.\nUnggah foto close-up kulit atau lesi pada tubuh manusia."
        )

    if status == "KULIT_SEHAT":
        return (
            {"Kulit Sehat / Normal (Tidak Ada Lesi)": 1.0},
            f"🔵 Kulit Sehat Terdeteksi:\n{detail}.\nTidak ditemukan bintik berpigmen atau lesi yang perlu diklasifikasikan sebagai melanoma."
        )

    if status == "PENYAKIT_LAIN":
        return (
            {"Kelainan Kulit Non-Melanoma": 1.0},
            f"🟠 Peringatan Kelainan Kulit Lain:\n{detail}.\nBukan karakteristik lesi berpigmen melanoma."
        )

    img_resized = img_rgb.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    prob_malignant = float(best_model.predict(img_array, verbose=0)[0][0])
    prob_benign = 1.0 - prob_malignant

    if 0.45 <= prob_malignant <= 0.55:
        pesan = f"🟡 Hasil Batas Ragu ({detail}):\nPola lesi berada di ambang batas (50:50). Disarankan pemeriksaan dermoskopi dokter kulit."
    elif prob_malignant > 0.55:
        pesan = f"🔴 Terindikasi Melanoma / Malignant ({detail}):\nLesi memiliki karakteristik kanker kulit melanoma. Segera konsultasikan ke dokter spesialis kulit."
    else:
        pesan = f"🟢 Terindikasi Jinak / Benign ({detail}):\nKarakteristik sesuai dengan tahi lalat normal atau lesi jinak."

    return {
        "Malignant (Kanker Melanoma)": prob_malignant,
        "Benign (Tahi Lalat Normal / Lesi Jinak)": prob_benign
    }, pesan

aplikasi = gr.Interface(
    fn=prediksi_melanoma,
    inputs=gr.Image(type="pil", label="Upload Citra Kulit / Dermoskopi"),
    outputs=[
        gr.Label(num_top_classes=2, label="Hasil Klasifikasi"),
        gr.Textbox(label="Status Validasi & Analisis Sistem", lines=4)
    ],
    title="Klasifikasi Kanker Kulit Melanoma (EfficientNetB0)",
    description="Aplikasi skrining citra lesi kulit menggunakan arsitektur Transfer Learning EfficientNetB0 yang dilengkapi Semantic Domain Guard."
)

if __name__ == "__main__":
    aplikasi.launch(share=True)