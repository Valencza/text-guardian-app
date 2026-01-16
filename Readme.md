## Retrain model moderasi teks

Aplikasi ini menggunakan model klasifikasi teks (`clean`, `spam`, `toxic`) berbasis **TF‑IDF + Logistic Regression** yang bisa dilatih ulang dari seed data dan koreksi manual. [scikit-learn](https://scikit-learn.org/1.4/tutorial/text_analytics/working_with_text_data.html)

### Sumber data training

Model dilatih dari dua sumber:

- `app/seed_messages.csv`  
  - Berisi seed contoh untuk tiap label (`clean`, `spam`, `toxic`) dalam beberapa bahasa (Indonesia, Inggris, Jawa, slang).  
  - Format: `text,label`.  
- Tabel `messages` di PostgreSQL  
  - Hanya baris yang kolom `label_manual`‑nya **tidak null** yang dipakai.  
  - Label manual ini diisi melalui UI halaman `/messages` ketika admin mengoreksi prediksi model. [labelstud](https://labelstud.io/blog/content-moderation-labeling-with-label-studio/)

Kedua sumber ini digabung, kemudian dibagi menjadi train/test dan dipakai untuk melatih ulang model.  

## Getting Started

### Prasyarat

- Git
- Node.js dan npm
- Docker & Docker Compose
- PostgreSQL (jika tidak menjalankan lewat Docker)

### Clone repository

```bash
git clone https://github.com/Valencza/text-guardian-app.git
cd text-guardian-app
```

### Install dependencies frontend

Jika proyek ini menggunakan frontend berbasis Node.js (misalnya Next.js/React):

```bash
cd frontend
npm install
```

Jika foldernya berbeda, sesuaikan dengan struktur projekmu, misalnya:

```bash
cd web
npm install
```

### Script retraining

Script untuk retraining ada di:

```bash
app/retrain_from_db.py
```

Alur script:

- Load `seed_messages.csv`.  
- Ambil data `text, label_manual` dari tabel `messages` (jika ada), rename menjadi kolom `label`.  
- Gabungkan seed data + manual label menjadi satu DataFrame.  
- Split train/test dengan `train_test_split(..., stratify=y)`.  
- Latih pipeline `TfidfVectorizer(ngram_range=(1, 2)) + LogisticRegression(max_iter=1000)`.  
- Cetak metrik `classification_report` ke stdout.  
- Simpan model ke `app/text_model.pkl` menggunakan `joblib`. [scikit-learn](https://scikit-learn.org/1.4/tutorial/text_analytics/working_with_text_data.html)

### Cara menjalankan retrain

Jalankan langkah ini setiap kali:

- Mengubah `app/seed_messages.csv`, atau  
- Menambahkan banyak koreksi manual di halaman `/messages`.  

Langkah:

```bash
cd ~/projects/text-guardian-app

# rebuild backend supaya seed_messages.csv baru ikut ke image
docker-compose build backend
docker-compose up -d

# jalankan retraining di dalam container backend
docker exec -it tg_backend python app/retrain_from_db.py

# restart backend agar FastAPI memuat text_model.pkl yang baru
docker-compose restart backend
```

Setelah langkah di atas, semua endpoint yang menggunakan model moderasi teks (misalnya `/chat` dan `/messages`) akan otomatis memakai model terbaru. [machinelearningmastery](https://machinelearningmastery.com/step-by-step-guide-to-deploying-machine-learning-models-with-fastapi-and-docker/)

### Siklus perbaikan model

Untuk meningkatkan kualitas model moderasi:

1. Gunakan aplikasi seperti biasa (misalnya lewat halaman `/chat`).  
2. Periksa prediksi di halaman `/messages`.  
3. Jika prediksi salah, ubah `Manual Label` ke `clean`, `spam`, atau `toxic` yang benar.  
4. Setelah terkumpul sejumlah koreksi manual, jalankan ulang langkah retrain di atas.  

Siklus **pakai → koreksi → retrain** ini membuat model semakin paham konteks bahasa sehari‑hari (termasuk kata kasar yang masih boleh vs toxic beneran) dan menyesuaikan dengan kebutuhan spesifik aplikasi. [labelstud](https://labelstud.io/templates/content_moderation)

## License

Mini project ini dirilis sebagai open source di bawah lisensi MIT.

Copyright (c) 2026
Garcia Fernanda Valenca Archadea

This project is licensed under the terms of the MIT License.
See the `LICENSE` file for details.
