from flask import Flask, render_template, request
import os
import cv2
import numpy as np
import joblib

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Pastikan folder penyimpanan gambar unggahan ada
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Muat objek kecerdasan buatan dari train.py
knn = joblib.load('model_knn.pkl')
scaler = joblib.load('scaler.pkl')
categories = joblib.load('categories.pkl')

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "Error: Tidak ada data file yang dikirim ke server."
    
    file = request.files['file']
    if file.filename == '':
        return "Error: Nama file kosong."
    
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        # Ekstraksi fitur gambar sesuai spesifikasi input KNN (32x32 flattened)
        img_array = cv2.imread(filepath)
        if img_array is None:
            return "Error: Berkas rusak atau bukan format citra digital yang valid."
            
        resized_array = cv2.resize(img_array, (32, 32))
        flatten_data = resized_array.flatten().reshape(1, -1)
        
        # Normalisasi Z-Score dan Prediksi Kelas
        scaled_data = scaler.transform(flatten_data)
        prediction_num = knn.predict(scaled_data)[0]
        hasil_buah = categories[prediction_num]
        
        # Kembalikan ke halaman web profesional hasil prediksi
        return render_template('result.html', hasil=hasil_buah.upper(), gambar_user=filepath)

if __name__ == '__main__':
    app.run(debug=True)