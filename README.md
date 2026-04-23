# 🍃 CNN Coffee Leaf Disease Classification Model

> Part of the **Kopi Greenhouse Aircontrol** ecosystem — an AI-powered model for detecting and classifying coffee leaf diseases using Convolutional Neural Networks (CNN).

---

## 📋 Table of Contents

- [Overview](#overview)
- [Disease Classes](#disease-classes)
- [Project Workflow](#project-workflow)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [How to Run](#how-to-run)
- [Related Repositories](#related-repositories)
- [License](#license)
- [Bahasa Indonesia](#-versi-bahasa-indonesia)

---

## Overview

This repository contains a deep learning model built with **TensorFlow/Keras** to classify coffee leaf diseases. The model is part of the **Kopi Greenhouse Aircontrol** smart greenhouse system, which integrates IoT-based environmental control with AI-powered plant health diagnostics.

The model is trained on a dataset of coffee leaf images and is capable of distinguishing between four categories: three disease types and one healthy class. Once trained, the model is exported in `.h5` format and served via a **FastAPI** backend, enabling real-time predictions from a mobile application.

---

## Disease Classes

The model classifies coffee leaf images into **4 categories**:

| Label | Disease | Description |
|---|---|---|
| `miner` | Coffee Leaf Miner | Damage caused by *Leucoptera coffeella* larvae boring into leaves |
| `nodisease` | Healthy | Leaf with no visible disease or damage |
| `phoma` | Phoma Leaf Spot | Fungal disease caused by *Phoma* spp., creating brown lesions |
| `rust` | Coffee Leaf Rust | Most destructive coffee disease caused by *Hemileia vastatrix* fungus |

---

## Project Workflow

```
1. Environment Setup (Google Colab + GPU T4)
        │
        ▼
2. Dataset Download (Kaggle API)
        │
        ▼
3. Data Exploration & Visualization
        │
        ▼
4. Dataset Splitting (Train / Validation / Test)
        │
        ▼
5. Data Preprocessing & Augmentation
        │
        ▼
6. CNN Model Architecture Definition
        │
        ▼
7. Model Training (50 Epochs)
        │
        ▼
8. Model Evaluation (Accuracy & Loss Plots)
        │
        ▼
9. Prediction Testing on Sample Images
        │
        ▼
10. Model Export → coffee_leaf_model.h5
```

### Detailed Steps

#### Step 1 — Environment Setup
The notebook runs on **Google Colab** with a **T4 GPU** accelerator for faster training. Required libraries (`tensorflow`, `matplotlib`, `kaggle`) are installed via `pip`.

#### Step 2 — Dataset Download
The dataset is downloaded directly from **Kaggle** using the Kaggle API. A `kaggle.json` credential file is uploaded to Colab, then the dataset `gauravduttakiit/coffee-leaf-diseases` is fetched and extracted automatically.

#### Step 3 — Data Exploration
The dataset directory structure is traversed to verify all image files across the four disease classes are available in both `train/` and `test/` subdirectories.

#### Step 4 — Dataset Splitting
The training dataset (1,264 images across 40 batches) is split into:
- **Training set**: ~80% (32 batches)
- **Validation set**: ~10% (4 batches)
- **Test set**: ~10% (4 batches)

#### Step 5 — Preprocessing & Augmentation
Images are resized to **256×256 pixels** and normalized to the `[0, 1]` range. Data augmentation techniques (random flipping, rotation) are applied to improve model generalization and reduce overfitting.

#### Step 6 — Model Architecture
A custom **CNN** is constructed using `tf.keras.Sequential` with multiple convolutional and pooling layers, followed by fully connected Dense layers and a Softmax output layer for 4-class classification.

#### Step 7 — Model Training
The model is compiled with the **Adam optimizer** and trained for **50 epochs** using the augmented training data, with validation performance monitored at each epoch.

#### Step 8 — Evaluation
Training and validation accuracy/loss curves are plotted using **Matplotlib** to assess model performance and detect overfitting.

#### Step 9 — Prediction Testing
Sample images from the test set are fed through the trained model to validate prediction correctness before export.

#### Step 10 — Model Export
The trained model is saved as `coffee_leaf_model.h5` and can be loaded directly by the **FastAPI** inference server.

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Coffee Leaf Diseases](https://www.kaggle.com/datasets/gauravduttakiit/coffee-leaf-diseases) |
| License | CC0 1.0 (Public Domain) |
| Total Training Images | 1,264 |
| Classes | 4 (`miner`, `nodisease`, `phoma`, `rust`) |
| Format | JPEG (`.jpg`) |
| Split Files | `train.csv`, `test.csv` |

### Dataset Directory Structure

```
coffee-leaf-diseases/
├── train.csv
├── test.csv
├── train/
│   ├── miner/
│   ├── nodisease/
│   ├── phoma/
│   └── rust/
└── test/
    ├── miner/
    ├── nodisease/
    ├── phoma/
    └── rust/
```

---

## Model Architecture

The model is a custom **Sequential CNN** built with TensorFlow/Keras:

```
Input Layer       → (256, 256, 3)
                   ↓
Data Augmentation → RandomFlip, RandomRotation
                   ↓
Rescaling         → Normalize to [0, 1]
                   ↓
Conv2D + ReLU     → 32 filters, (3×3) kernel
MaxPooling2D      → (2×2)
                   ↓
Conv2D + ReLU     → 64 filters, (3×3) kernel
MaxPooling2D      → (2×2)
                   ↓
Conv2D + ReLU     → 64 filters, (3×3) kernel
MaxPooling2D      → (2×2)
                   ↓
Conv2D + ReLU     → 64 filters, (3×3) kernel
MaxPooling2D      → (2×2)
                   ↓
Conv2D + ReLU     → 64 filters, (3×3) kernel
MaxPooling2D      → (2×2)
                   ↓
Conv2D + ReLU     → 64 filters, (3×3) kernel
MaxPooling2D      → (2×2)
                   ↓
Flatten
Dense (64)        → ReLU
Dense (4)         → Softmax
                   ↓
Output            → 4-class probabilities
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 256 × 256 pixels |
| Channels | 3 (RGB) |
| Batch Size | 32 |
| Epochs | 50 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Metrics | Accuracy |
| Platform | Google Colab (T4 GPU) |
| Framework | TensorFlow 2.18.0 / Keras 3.6.0 |

---

## Results

The model is evaluated on the held-out test set after 50 epochs of training. Training history plots (accuracy and loss per epoch) are generated to visualize model performance. The exported `.h5` model file is used directly in the inference API.

---

## How to Run

### Prerequisites
- A **Google account** (for Colab)
- A **Kaggle account** with API credentials (`kaggle.json`)

### Steps

1. **Open the notebook** in Google Colab:
   - Upload `cnn-coffee-leaf-diseases-classification.ipynb` to Google Colab
   - Set the runtime to **GPU** (T4 recommended): `Runtime → Change runtime type → T4 GPU`

2. **Upload Kaggle credentials**:
   - Download your `kaggle.json` from [Kaggle Account Settings](https://www.kaggle.com/settings)
   - Run the first cell and upload the file when prompted

3. **Run all cells** sequentially:
   ```
   Runtime → Run all  (or Ctrl+F9)
   ```

4. **Download the trained model**:
   - After training completes, the model is saved as `coffee_leaf_model.h5`
   - Download it from the Colab file browser or using:
     ```python
     from google.colab import files
     files.download('coffee_leaf_model.h5')
     ```

5. **Deploy the model** to the [Kopi Greenhouse Aircontrol API](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) server.

---

## Related Repositories

This model is part of the **Kopi Greenhouse Aircontrol** ecosystem:

| Repository | Description |
|---|---|
| [kopi-greenhouse-aircontrol-api](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) | FastAPI backend — serves this model as a REST API |
| [kopi-greenhouse-aircontrol-web](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-web) | Next.js web dashboard for monitoring & control |
| [iqacs-kopi-nursery](https://github.com/agungkurniawanid/iqacs-kopi-nursery) | Flutter mobile app for scanning leaves & viewing results |

---

## License

This project is open-sourced for educational and research purposes. The dataset is licensed under **CC0 1.0 (Public Domain)** by Kaggle contributor `gauravduttakiit`.

---
---

# 🇮🇩 Versi Bahasa Indonesia

# 🍃 Model CNN Klasifikasi Penyakit Daun Kopi

> Bagian dari ekosistem **Kopi Greenhouse Aircontrol** — model AI untuk mendeteksi dan mengklasifikasikan penyakit daun kopi menggunakan Convolutional Neural Network (CNN).

---

## 📋 Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Kelas Penyakit](#kelas-penyakit)
- [Alur Project](#alur-project)
- [Dataset](#dataset-1)
- [Arsitektur Model](#arsitektur-model)
- [Konfigurasi Training](#konfigurasi-training)
- [Cara Menjalankan](#cara-menjalankan)

---

## Gambaran Umum

Repository ini berisi model deep learning yang dibangun menggunakan **TensorFlow/Keras** untuk mengklasifikasikan penyakit daun kopi. Model ini merupakan bagian dari sistem **greenhouse cerdas Kopi Greenhouse Aircontrol** yang mengintegrasikan kontrol lingkungan berbasis IoT dengan diagnosis kesehatan tanaman berbasis AI.

Model dilatih pada dataset gambar daun kopi dan mampu membedakan empat kategori: tiga jenis penyakit dan satu kelas daun sehat. Setelah pelatihan selesai, model diekspor dalam format `.h5` dan dijalankan melalui server **FastAPI**, yang memungkinkan prediksi secara real-time dari aplikasi mobile.

---

## Kelas Penyakit

Model mengklasifikasikan gambar daun kopi ke dalam **4 kategori**:

| Label | Penyakit | Keterangan |
|---|---|---|
| `miner` | Penggerek Daun Kopi | Kerusakan akibat larva *Leucoptera coffeella* yang menggerek daun |
| `nodisease` | Sehat | Daun tanpa penyakit atau kerusakan yang terlihat |
| `phoma` | Bercak Daun Phoma | Penyakit jamur akibat *Phoma* spp., membentuk lesi coklat |
| `rust` | Karat Daun Kopi | Penyakit kopi paling merusak yang disebabkan jamur *Hemileia vastatrix* |

---

## Alur Project

```
1. Persiapan Lingkungan (Google Colab + GPU T4)
        │
        ▼
2. Download Dataset (Kaggle API)
        │
        ▼
3. Eksplorasi & Visualisasi Data
        │
        ▼
4. Pembagian Dataset (Train / Validasi / Test)
        │
        ▼
5. Preprocessing & Augmentasi Data
        │
        ▼
6. Definisi Arsitektur Model CNN
        │
        ▼
7. Pelatihan Model (50 Epoch)
        │
        ▼
8. Evaluasi Model (Grafik Akurasi & Loss)
        │
        ▼
9. Uji Prediksi pada Gambar Sampel
        │
        ▼
10. Export Model → coffee_leaf_model.h5
```

### Penjelasan Setiap Langkah

#### Langkah 1 — Persiapan Lingkungan
Notebook dijalankan di **Google Colab** dengan akselerator **GPU T4** untuk mempercepat proses pelatihan. Library yang diperlukan (`tensorflow`, `matplotlib`, `kaggle`) diinstal melalui `pip`.

#### Langkah 2 — Download Dataset
Dataset diunduh langsung dari **Kaggle** menggunakan Kaggle API. File kredensial `kaggle.json` diunggah ke Colab, kemudian dataset `gauravduttakiit/coffee-leaf-diseases` diambil dan diekstrak secara otomatis.

#### Langkah 3 — Eksplorasi Data
Struktur direktori dataset ditelusuri untuk memverifikasi seluruh file gambar dari empat kelas penyakit tersedia di subdirektori `train/` dan `test/`.

#### Langkah 4 — Pembagian Dataset
Dataset pelatihan (1.264 gambar dalam 40 batch) dibagi menjadi:
- **Set Pelatihan**: ~80% (32 batch)
- **Set Validasi**: ~10% (4 batch)
- **Set Pengujian**: ~10% (4 batch)

#### Langkah 5 — Preprocessing & Augmentasi
Gambar diubah ukurannya menjadi **256×256 piksel** dan dinormalisasi ke rentang `[0, 1]`. Teknik augmentasi data (pembalikan acak, rotasi) diterapkan untuk meningkatkan generalisasi model dan mengurangi overfitting.

#### Langkah 6 — Arsitektur Model
CNN kustom dibangun menggunakan `tf.keras.Sequential` dengan beberapa lapisan konvolusi dan pooling, diikuti oleh lapisan Dense fully connected dan lapisan output Softmax untuk klasifikasi 4 kelas.

#### Langkah 7 — Pelatihan Model
Model dikompilasi dengan **optimizer Adam** dan dilatih selama **50 epoch** menggunakan data pelatihan yang telah diaugmentasi, dengan performa validasi dipantau di setiap epoch.

#### Langkah 8 — Evaluasi
Kurva akurasi dan loss pelatihan serta validasi diplot menggunakan **Matplotlib** untuk menilai performa model dan mendeteksi overfitting.

#### Langkah 9 — Uji Prediksi
Gambar sampel dari set pengujian dimasukkan ke model yang telah dilatih untuk memvalidasi kebenaran prediksi sebelum diekspor.

#### Langkah 10 — Export Model
Model yang telah dilatih disimpan sebagai `coffee_leaf_model.h5` dan dapat dimuat langsung oleh server inferensi **FastAPI**.

---

## Dataset (ID)

| Properti | Nilai |
|---|---|
| Sumber | [Kaggle — Coffee Leaf Diseases](https://www.kaggle.com/datasets/gauravduttakiit/coffee-leaf-diseases) |
| Lisensi | CC0 1.0 (Domain Publik) |
| Total Gambar Pelatihan | 1.264 |
| Kelas | 4 (`miner`, `nodisease`, `phoma`, `rust`) |
| Format | JPEG (`.jpg`) |
| File Split | `train.csv`, `test.csv` |

### Struktur Direktori Dataset

```
coffee-leaf-diseases/
├── train.csv
├── test.csv
├── train/
│   ├── miner/       ← gambar daun terserang penggerek
│   ├── nodisease/   ← gambar daun sehat
│   ├── phoma/       ← gambar daun terserang phoma
│   └── rust/        ← gambar daun terserang karat
└── test/
    ├── miner/
    ├── nodisease/
    ├── phoma/
    └── rust/
```

---

## Arsitektur Model

Model merupakan **CNN Sequential** kustom yang dibangun dengan TensorFlow/Keras:

```
Layer Input       → (256, 256, 3)
                   ↓
Augmentasi Data   → RandomFlip, RandomRotation
                   ↓
Rescaling         → Normalisasi ke [0, 1]
                   ↓
Conv2D + ReLU     → 32 filter, kernel (3×3)
MaxPooling2D      → (2×2)
                   ↓
Conv2D + ReLU     → 64 filter, kernel (3×3)
MaxPooling2D      → (2×2)
                   ↓
[diulang 4x]
                   ↓
Flatten
Dense (64)        → ReLU
Dense (4)         → Softmax
                   ↓
Output            → Probabilitas 4 kelas
```

---

## Konfigurasi Training

| Parameter | Nilai |
|---|---|
| Ukuran Gambar | 256 × 256 piksel |
| Channels | 3 (RGB) |
| Batch Size | 32 |
| Epoch | 50 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Metrik | Akurasi |
| Platform | Google Colab (GPU T4) |
| Framework | TensorFlow 2.18.0 / Keras 3.6.0 |

---

## Cara Menjalankan

### Prasyarat
- **Akun Google** (untuk Colab)
- **Akun Kaggle** dengan kredensial API (`kaggle.json`)

### Langkah-langkah

1. **Buka notebook** di Google Colab:
   - Upload `cnn-coffee-leaf-diseases-classification.ipynb` ke Google Colab
   - Atur runtime ke **GPU** (T4 direkomendasikan): `Runtime → Change runtime type → T4 GPU`

2. **Upload kredensial Kaggle**:
   - Unduh `kaggle.json` dari [Pengaturan Akun Kaggle](https://www.kaggle.com/settings)
   - Jalankan sel pertama dan upload file saat diminta

3. **Jalankan semua sel** secara berurutan:
   ```
   Runtime → Run all  (atau Ctrl+F9)
   ```

4. **Download model yang telah dilatih**:
   - Setelah pelatihan selesai, model tersimpan sebagai `coffee_leaf_model.h5`
   - Download dari file browser Colab atau menggunakan:
     ```python
     from google.colab import files
     files.download('coffee_leaf_model.h5')
     ```

5. **Deploy model** ke server [Kopi Greenhouse Aircontrol API](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api).

---

## Repository Terkait

Model ini adalah bagian dari ekosistem **Kopi Greenhouse Aircontrol**:

| Repository | Deskripsi |
|---|---|
| [kopi-greenhouse-aircontrol-api](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) | Backend FastAPI — menyajikan model ini sebagai REST API |
| [kopi-greenhouse-aircontrol-web](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-web) | Dashboard web Next.js untuk monitoring & kontrol |
| [iqacs-kopi-nursery](https://github.com/agungkurniawanid/iqacs-kopi-nursery) | Aplikasi mobile Flutter untuk scan daun & melihat hasil |

---

## Lisensi

Project ini bersifat open-source untuk tujuan edukasi dan penelitian. Dataset dilisensikan di bawah **CC0 1.0 (Domain Publik)** oleh kontributor Kaggle `gauravduttakiit`.
