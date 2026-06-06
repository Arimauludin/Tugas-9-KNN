import os
import cv2
import numpy as np
import joblib
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. Langsung kunci ke folder Training yang sudah kamu buat sejajar dengan train.py
DATADIR = Path("./Training")

print(f"Mencari dataset di: {DATADIR.resolve()}")

# Mengambil semua sub-folder nama buah (Apple, Orange)
CATEGORIES = [f.name for f in DATADIR.iterdir() if f.is_dir()]
print(f"📂 Folder buah yang dideteksi: {CATEGORIES}")

if not CATEGORIES:
    print(f"❌ ERROR: Folder '{DATADIR}' kosong atau sub-folder buah tidak terbaca.")
    exit()

IMG_SIZE = 32
data = []
labels = []

print("⏳ Sedang membaca gambar...")
for category in CATEGORIES:
    path = DATADIR / category
    label_num = CATEGORIES.index(category)
    file_list = list(path.glob("*"))
    print(f"   -> Membaca {len(file_list)} gambar dari folder: {category}")
    
    for img_path in file_list:
        try:
            img_array = cv2.imread(str(img_path))
            if img_array is not None:
                resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                data.append(resized_array.flatten())
                labels.append(label_num)
        except Exception as e:
            pass

X = np.array(data)
y = np.array(labels)

if len(X) == 0:
    print("❌ ERROR: Tidak ada gambar yang berhasil dibaca di dalam folder Apple atau Orange!")
    exit()

print(f"✅ Berhasil membaca total {len(X)} gambar.")

# 2. Normalisasi Fitur dengan StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Latih dengan Algoritma KNN (n_neighbors=1 karena data pancingan sedikit)
print("🚀 Memulai training algoritma KNN...")
knn_model = KNeighborsClassifier(n_neighbors=1)
knn_model.fit(X_scaled, y)

# 4. Simpan hasil training agar bisa dipakai di Flask app.py
joblib.dump(knn_model, 'model_knn.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(CATEGORIES, 'categories.pkl')
print("🎉 SELESAI! File model_knn.pkl, scaler.pkl, dan categories.pkl berhasil dibuat.")