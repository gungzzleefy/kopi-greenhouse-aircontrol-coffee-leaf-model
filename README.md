# 🍃 CNN Coffee Leaf Disease Classification Model

> Part of the **Kopi Greenhouse Aircontrol** ecosystem — an AI-powered deep learning model for detecting and classifying coffee leaf diseases using Convolutional Neural Networks (CNN), trained on Google Colab with GPU acceleration and exported as an `.h5` model for real-time inference via FastAPI.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Repository Description](#repository-description)
- [Disease Classes](#disease-classes)
- [Project Workflow](#project-workflow)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [How to Run](#how-to-run)
- [Dependencies](#dependencies)
- [Related Repositories](#related-repositories)
- [License](#license)
- [Versi Bahasa Indonesia](#-versi-bahasa-indonesia)

---

## Overview

This repository contains a deep learning model built with **TensorFlow 2.18.0 / Keras 3.6.0** to classify coffee leaf diseases from images. The model is a core component of the **Kopi Greenhouse Aircontrol** smart greenhouse system, which integrates IoT-based environmental monitoring and control with AI-powered plant health diagnostics.

The model is trained on the `gauravduttakiit/coffee-leaf-diseases` dataset from Kaggle, containing **1,264 labeled images** distributed across four categories: three disease types and one healthy class. The training is conducted entirely in **Google Colab** using a **T4 GPU** for fast computation.

Once trained over **50 epochs**, the model is exported as `coffee_leaf_model.h5`. This file is then loaded by the **Kopi Greenhouse Aircontrol API** (FastAPI backend) to serve real-time predictions from the **IQACS Kopi Nursery** Flutter mobile application, where users can scan coffee leaves and receive instant diagnostic results.

---

## Repository Description

> **Suggested GitHub Repository Description:**
>
> *A TensorFlow/Keras CNN model trained to classify coffee leaf diseases (Leaf Miner, Phoma Leaf Spot, Coffee Leaf Rust, and Healthy) from images. Part of the Kopi Greenhouse Aircontrol ecosystem — trained on Google Colab with T4 GPU, exported as `.h5`, and deployed via FastAPI for real-time inference in a smart greenhouse IoT system.*

---

## Disease Classes

The model classifies coffee leaf images into **4 categories**:

| Label | Disease | Causal Agent | Description |
|---|---|---|---|
| `miner` | Coffee Leaf Miner | *Leucoptera coffeella* | Damage caused by larvae boring serpentine mines into leaf tissue |
| `nodisease` | Healthy Leaf | — | Leaf with no visible disease, damage, or lesions |
| `phoma` | Phoma Leaf Spot | *Phoma* spp. | Fungal disease creating circular brown lesions, often with yellow halos |
| `rust` | Coffee Leaf Rust | *Hemileia vastatrix* | Most destructive coffee disease globally; causes orange powdery pustules |

---

## Project Workflow

```
1. Environment Setup (Google Colab + T4 GPU)
        │
        ▼
2. Library Installation (TensorFlow, Keras, Kaggle)
        │
        ▼
3. Kaggle API Authentication & Dataset Download
        │
        ▼
4. Dataset Extraction & Directory Traversal
        │
        ▼
5. Dataset Loading with image_dataset_from_directory
        │
        ▼
6. Dataset Splitting (Train 80% / Validation 10% / Test 10%)
        │
        ▼
7. Data Preprocessing & Augmentation Pipeline
        │
        ▼
8. CNN Model Architecture Definition (Sequential)
        │
        ▼
9. Model Compilation (Adam Optimizer + SparseCategoricalCrossentropy)
        │
        ▼
10. Model Training (50 Epochs with Validation Monitoring)
        │
        ▼
11. Accuracy & Loss Visualization (Matplotlib)
        │
        ▼
12. Prediction Testing on Sample Images
        │
        ▼
13. Model Export → coffee_leaf_model.h5
```

### Detailed Steps

#### Step 1 — Environment Setup
The notebook is designed to run on **Google Colab** with a **T4 GPU** runtime for hardware-accelerated training. Required libraries are installed via `pip`:

```bash
pip install tensorflow matplotlib ipython kaggle
pip install --upgrade tensorflow keras
```

#### Step 2 — Kaggle API Authentication & Dataset Download
A `kaggle.json` credential file is uploaded via `google.colab.files.upload()`. It is then moved to `~/.kaggle/` with proper permissions (`chmod 600`). The dataset is downloaded using:

```bash
kaggle datasets download -d gauravduttakiit/coffee-leaf-diseases
unzip coffee-leaf-diseases.zip -d ./coffee-leaf-diseases
```

#### Step 3 — Dataset Exploration
The dataset directory is traversed using `os.walk()` to verify that all image files exist across the four disease class subdirectories in both `train/` and `test/` splits.

#### Step 4 — Dataset Loading
The training images are loaded using `tf.keras.preprocessing.image_dataset_from_directory()`:
- **Seed**: 123 (for reproducibility)
- **Shuffle**: True
- **Image Size**: 256 × 256
- **Batch Size**: 32
- **Total Batches Found**: 40 (1,264 images)

Class names are automatically inferred: `['miner', 'nodisease', 'phoma', 'rust']`

#### Step 5 — Dataset Splitting
The 40-batch training dataset is split as follows:

| Split | Batches | Images (approx.) | Ratio |
|---|---|---|---|
| Training | 32 | ~1,011 | 80% |
| Validation | 4 | ~126 | 10% |
| Test | 4 | ~127 | 10% |

#### Step 6 — Preprocessing & Augmentation
Images are processed through an inline augmentation pipeline embedded in the model:
- **Rescaling**: Normalizes pixel values from `[0, 255]` → `[0, 1]`
- **RandomFlip**: Randomly flips images horizontally and/or vertically
- **RandomRotation**: Randomly rotates images by a fraction of 2π

This augmentation strategy improves generalization and reduces overfitting without requiring external preprocessing scripts.

#### Step 7 — Model Architecture
A custom **Sequential CNN** is built using `tf.keras.Sequential`. The full layer stack is defined inline (see [Model Architecture](#model-architecture) section).

#### Step 8 — Model Compilation & Training
The model is compiled with:
- **Optimizer**: Adam
- **Loss**: Sparse Categorical Crossentropy
- **Metrics**: Accuracy

Training runs for **50 epochs** using the augmented training dataset, with validation accuracy and loss tracked every epoch.

#### Step 9 — Evaluation & Visualization
Post-training, accuracy and loss curves for both training and validation sets are plotted using **Matplotlib** to visually assess:
- Convergence speed
- Overfitting tendencies (gap between train and validation curves)

#### Step 10 — Prediction Testing
Sample images from the test set are passed through the trained model using `model.predict()`. The predicted class index is mapped back to the class name and displayed alongside the actual label for manual verification.

#### Step 11 — Model Export
The final trained model is saved to disk:

```python
model.save("coffee_leaf_model.h5")
```

The file can be downloaded from the Colab file browser or programmatically:

```python
from google.colab import files
files.download("coffee_leaf_model.h5")
```

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Coffee Leaf Diseases](https://www.kaggle.com/datasets/gauravduttakiit/coffee-leaf-diseases) |
| Author | `gauravduttakiit` |
| License | CC0 1.0 (Public Domain) |
| Total Training Images | 1,264 |
| Classes | 4 (`miner`, `nodisease`, `phoma`, `rust`) |
| Image Format | JPEG (`.jpg`) |
| Split Files | `train.csv`, `test.csv` |

### Dataset Directory Structure

```
coffee-leaf-diseases/
├── train.csv
├── test.csv
├── train/
│   ├── miner/       ← leaf miner damage images
│   ├── nodisease/   ← healthy leaf images
│   ├── phoma/       ← phoma leaf spot images
│   └── rust/        ← coffee leaf rust images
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
Input Layer         → (256, 256, 3)
                      ↓
Data Augmentation   → RandomFlip("horizontal_and_vertical")
                      RandomRotation(0.2)
                      ↓
Rescaling           → Normalize to [0, 1]
                      ↓
Conv2D + ReLU       → 32 filters, (3×3) kernel, padding="same"
MaxPooling2D        → (2×2)
                      ↓
Conv2D + ReLU       → 64 filters, (3×3) kernel, padding="same"
MaxPooling2D        → (2×2)
                      ↓
Conv2D + ReLU       → 64 filters, (3×3) kernel, padding="same"
MaxPooling2D        → (2×2)
                      ↓
Conv2D + ReLU       → 64 filters, (3×3) kernel, padding="same"
MaxPooling2D        → (2×2)
                      ↓
Conv2D + ReLU       → 64 filters, (3×3) kernel, padding="same"
MaxPooling2D        → (2×2)
                      ↓
Conv2D + ReLU       → 64 filters, (3×3) kernel, padding="same"
MaxPooling2D        → (2×2)
                      ↓
Flatten
                      ↓
Dense (64)          → ReLU activation
                      ↓
Dense (4)           → Softmax activation
                      ↓
Output              → 4-class probability distribution
```

**Total depth**: 6 Conv2D + MaxPooling blocks → Flatten → 2 Dense layers

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image Width | 256 pixels |
| Image Height | 256 pixels |
| Color Channels | 3 (RGB) |
| Batch Size | 32 |
| Epochs | 50 |
| Optimizer | Adam (default lr=0.001) |
| Loss Function | Sparse Categorical Crossentropy |
| Metrics | Accuracy |
| Training Batches | 32 of 40 |
| Validation Batches | 4 of 40 |
| Test Batches | 4 of 40 |
| Platform | Google Colab |
| Accelerator | T4 GPU |
| TensorFlow Version | 2.18.0 |
| Keras Version | 3.6.0 |
| Python Version | 3.10 |

---

## Results

The model is evaluated through:
- **Training & Validation Accuracy/Loss plots** generated using Matplotlib after 50 epochs
- **Sample Prediction Testing** on held-out test images before final export

The exported `coffee_leaf_model.h5` file is production-ready and directly loadable by the **FastAPI inference server**.

---

## How to Run

### Prerequisites

- A **Google Account** (for Colab access)
- A **Kaggle Account** with API credentials (`kaggle.json`)
  - Download from: [https://www.kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New Token

### Steps

1. **Open the notebook in Google Colab**
   - Upload `cnn-coffee-leaf-diseases-classification.ipynb` to [Google Colab](https://colab.research.google.com/)
   - Set the runtime to GPU: `Runtime → Change runtime type → T4 GPU`

2. **Run Cell 1 — Setup & Dataset Download**
   - When prompted, upload your `kaggle.json` file
   - The cell will automatically download and extract the dataset

3. **Run all remaining cells sequentially**
   ```
   Runtime → Run all  (or Ctrl+F9)
   ```

4. **Download the trained model**
   ```python
   from google.colab import files
   files.download('coffee_leaf_model.h5')
   ```

5. **Deploy to the API server**
   - Place `coffee_leaf_model.h5` in the [Kopi Greenhouse Aircontrol API](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) project and start the FastAPI server.

---

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| `tensorflow` | 2.18.0 | Core deep learning framework |
| `keras` | 3.6.0 | High-level neural network API |
| `numpy` | 1.26.4 | Numerical computing |
| `matplotlib` | 3.7.1 | Training visualization |
| `kaggle` | 1.6.17 | Dataset download via API |
| `h5py` | 3.11.0 | Model saving in `.h5` format |
| `pillow` | 10.4.0 | Image processing |

---

## Related Repositories

This model is part of the **Kopi Greenhouse Aircontrol** ecosystem:

| Repository | Role | Description |
|---|---|---|
| [kopi-greenhouse-aircontrol-api](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) | AI Inference Backend | FastAPI server that loads this model and serves predictions as a REST API |
| [kopi-greenhouse-aircontrol-web](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-web) | Web Dashboard | Next.js dashboard for real-time greenhouse monitoring and environmental control |
| [iqacs-kopi-nursery](https://github.com/agungkurniawanid/iqacs-kopi-nursery) | Mobile App | Flutter app for scanning coffee leaves and displaying AI-based disease diagnosis |

---

## License

This project is open-sourced for educational and research purposes. The dataset is licensed under **CC0 1.0 (Public Domain)** by Kaggle contributor `gauravduttakiit`. The notebook and model architecture are freely usable for non-commercial academic work.

---
---

# 🇮🇩 Versi Bahasa Indonesia

# 🍃 Model CNN Klasifikasi Penyakit Daun Kopi

> Bagian dari ekosistem **Kopi Greenhouse Aircontrol** — model deep learning berbasis AI untuk mendeteksi dan mengklasifikasikan penyakit daun kopi menggunakan Convolutional Neural Network (CNN), dilatih di Google Colab dengan akselerasi GPU dan diekspor sebagai model `.h5` untuk inferensi real-time melalui FastAPI.

---

## 📋 Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Deskripsi Repository](#deskripsi-repository)
- [Kelas Penyakit](#kelas-penyakit)
- [Alur Project](#alur-project)
- [Dataset](#dataset-id)
- [Arsitektur Model](#arsitektur-model)
- [Konfigurasi Training](#konfigurasi-training)
- [Cara Menjalankan](#cara-menjalankan)
- [Dependensi](#dependensi)
- [Repository Terkait](#repository-terkait)

---

## Gambaran Umum

Repository ini berisi model deep learning yang dibangun menggunakan **TensorFlow 2.18.0 / Keras 3.6.0** untuk mengklasifikasikan penyakit daun kopi dari gambar. Model ini merupakan komponen inti dari sistem **greenhouse cerdas Kopi Greenhouse Aircontrol**, yang mengintegrasikan pemantauan dan kontrol lingkungan berbasis IoT dengan diagnosis kesehatan tanaman berbasis AI.

Model dilatih pada dataset `gauravduttakiit/coffee-leaf-diseases` dari Kaggle, yang berisi **1.264 gambar berlabel** yang didistribusikan ke dalam empat kategori: tiga jenis penyakit dan satu kelas daun sehat. Pelatihan dilakukan seluruhnya di **Google Colab** menggunakan **GPU T4** untuk komputasi yang cepat.

Setelah dilatih selama **50 epoch**, model diekspor sebagai `coffee_leaf_model.h5`. File ini kemudian dimuat oleh **Kopi Greenhouse Aircontrol API** (backend FastAPI) untuk melayani prediksi real-time dari aplikasi mobile Flutter **IQACS Kopi Nursery**, di mana pengguna dapat memindai daun kopi dan mendapatkan hasil diagnosis secara instan.

---

## Deskripsi Repository

> **Saran Deskripsi Repository GitHub:**
>
> *Model CNN TensorFlow/Keras yang dilatih untuk mengklasifikasikan penyakit daun kopi (Penggerek Daun, Bercak Daun Phoma, Karat Daun Kopi, dan Sehat) dari gambar. Bagian dari ekosistem Kopi Greenhouse Aircontrol — dilatih di Google Colab dengan GPU T4, diekspor sebagai `.h5`, dan di-deploy via FastAPI untuk inferensi real-time dalam sistem IoT greenhouse cerdas.*

---

## Kelas Penyakit

Model mengklasifikasikan gambar daun kopi ke dalam **4 kategori**:

| Label | Penyakit | Penyebab | Keterangan |
|---|---|---|---|
| `miner` | Penggerek Daun Kopi | *Leucoptera coffeella* | Kerusakan akibat larva yang menggerek terowongan berliku di jaringan daun |
| `nodisease` | Daun Sehat | — | Daun tanpa penyakit, kerusakan, atau lesi yang terlihat |
| `phoma` | Bercak Daun Phoma | *Phoma* spp. | Penyakit jamur yang menciptakan lesi coklat bulat, sering dengan halo kuning |
| `rust` | Karat Daun Kopi | *Hemileia vastatrix* | Penyakit kopi paling merusak di dunia; menyebabkan pustula berwarna oranye |

---

## Alur Project

```
1. Persiapan Lingkungan (Google Colab + GPU T4)
        │
        ▼
2. Instalasi Library (TensorFlow, Keras, Kaggle)
        │
        ▼
3. Autentikasi Kaggle API & Download Dataset
        │
        ▼
4. Ekstraksi Dataset & Penelusuran Direktori
        │
        ▼
5. Pemuatan Dataset dengan image_dataset_from_directory
        │
        ▼
6. Pembagian Dataset (Train 80% / Validasi 10% / Test 10%)
        │
        ▼
7. Pipeline Preprocessing & Augmentasi Data
        │
        ▼
8. Definisi Arsitektur Model CNN (Sequential)
        │
        ▼
9. Kompilasi Model (Adam Optimizer + SparseCategoricalCrossentropy)
        │
        ▼
10. Pelatihan Model (50 Epoch dengan Pemantauan Validasi)
        │
        ▼
11. Visualisasi Akurasi & Loss (Matplotlib)
        │
        ▼
12. Uji Prediksi pada Gambar Sampel
        │
        ▼
13. Export Model → coffee_leaf_model.h5
```

### Penjelasan Setiap Langkah

#### Langkah 1 — Persiapan Lingkungan
Notebook dirancang untuk dijalankan di **Google Colab** dengan runtime **GPU T4** untuk pelatihan yang dipercepat oleh perangkat keras. Library yang diperlukan diinstal via `pip`:

```bash
pip install tensorflow matplotlib ipython kaggle
pip install --upgrade tensorflow keras
```

#### Langkah 2 — Autentikasi Kaggle API & Download Dataset
File kredensial `kaggle.json` diunggah menggunakan `google.colab.files.upload()`. Kemudian dipindahkan ke `~/.kaggle/` dengan izin yang sesuai (`chmod 600`). Dataset diunduh menggunakan:

```bash
kaggle datasets download -d gauravduttakiit/coffee-leaf-diseases
unzip coffee-leaf-diseases.zip -d ./coffee-leaf-diseases
```

#### Langkah 3 — Eksplorasi Dataset
Direktori dataset ditelusuri menggunakan `os.walk()` untuk memverifikasi bahwa semua file gambar ada di keempat subdirektori kelas penyakit dalam split `train/` dan `test/`.

#### Langkah 4 — Pemuatan Dataset
Gambar pelatihan dimuat menggunakan `tf.keras.preprocessing.image_dataset_from_directory()`:
- **Seed**: 123 (untuk reprodusibilitas)
- **Shuffle**: True
- **Ukuran Gambar**: 256 × 256
- **Batch Size**: 32
- **Total Batch Ditemukan**: 40 (1.264 gambar)

Nama kelas diperoleh secara otomatis: `['miner', 'nodisease', 'phoma', 'rust']`

#### Langkah 5 — Pembagian Dataset
Dataset pelatihan 40 batch dibagi sebagai berikut:

| Split | Batch | Gambar (perkiraan) | Rasio |
|---|---|---|---|
| Pelatihan | 32 | ~1.011 | 80% |
| Validasi | 4 | ~126 | 10% |
| Pengujian | 4 | ~127 | 10% |

#### Langkah 6 — Preprocessing & Augmentasi
Gambar diproses melalui pipeline augmentasi yang tertanam dalam model:
- **Rescaling**: Menormalisasi nilai piksel dari `[0, 255]` → `[0, 1]`
- **RandomFlip**: Membalik gambar secara acak (horizontal dan/atau vertikal)
- **RandomRotation**: Memutar gambar secara acak sebesar sebagian dari 2π

#### Langkah 7 — Pelatihan Model
Model dikompilasi dan dilatih selama **50 epoch** menggunakan dataset pelatihan yang telah diaugmentasi, dengan akurasi dan loss validasi dipantau setiap epoch.

#### Langkah 8 — Evaluasi & Visualisasi
Kurva akurasi dan loss untuk set pelatihan dan validasi diplot menggunakan **Matplotlib** untuk menilai kecepatan konvergensi dan kecenderungan overfitting.

#### Langkah 9 — Uji Prediksi
Gambar sampel dari set pengujian dilewatkan melalui model menggunakan `model.predict()`. Indeks kelas yang diprediksi dipetakan kembali ke nama kelas dan ditampilkan bersama label aktual untuk verifikasi manual.

#### Langkah 10 — Export Model
Model yang telah dilatih disimpan ke disk:

```python
model.save("coffee_leaf_model.h5")
```

File dapat diunduh dari browser file Colab atau secara programatik:

```python
from google.colab import files
files.download("coffee_leaf_model.h5")
```

---

## Dataset (ID)

| Properti | Nilai |
|---|---|
| Sumber | [Kaggle — Coffee Leaf Diseases](https://www.kaggle.com/datasets/gauravduttakiit/coffee-leaf-diseases) |
| Penulis | `gauravduttakiit` |
| Lisensi | CC0 1.0 (Domain Publik) |
| Total Gambar Pelatihan | 1.264 |
| Kelas | 4 (`miner`, `nodisease`, `phoma`, `rust`) |
| Format Gambar | JPEG (`.jpg`) |
| File Split | `train.csv`, `test.csv` |

### Struktur Direktori Dataset

```
coffee-leaf-diseases/
├── train.csv
├── test.csv
├── train/
│   ├── miner/       ← gambar kerusakan penggerek daun
│   ├── nodisease/   ← gambar daun sehat
│   ├── phoma/       ← gambar bercak daun phoma
│   └── rust/        ← gambar karat daun kopi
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
Layer Input         → (256, 256, 3)
                      ↓
Augmentasi Data     → RandomFlip("horizontal_and_vertical")
                      RandomRotation(0.2)
                      ↓
Rescaling           → Normalisasi ke [0, 1]
                      ↓
Conv2D + ReLU       → 32 filter, kernel (3×3), padding="same"
MaxPooling2D        → (2×2)
                      ↓
Conv2D + ReLU       → 64 filter, kernel (3×3), padding="same"
MaxPooling2D        → (2×2)
                      ↓
[diulang 4x lagi dengan 64 filter]
                      ↓
Flatten
                      ↓
Dense (64)          → Aktivasi ReLU
                      ↓
Dense (4)           → Aktivasi Softmax
                      ↓
Output              → Distribusi probabilitas 4 kelas
```

---

## Konfigurasi Training

| Parameter | Nilai |
|---|---|
| Lebar Gambar | 256 piksel |
| Tinggi Gambar | 256 piksel |
| Channel Warna | 3 (RGB) |
| Batch Size | 32 |
| Epoch | 50 |
| Optimizer | Adam (lr default=0.001) |
| Loss Function | Sparse Categorical Crossentropy |
| Metrik | Akurasi |
| Batch Pelatihan | 32 dari 40 |
| Batch Validasi | 4 dari 40 |
| Batch Pengujian | 4 dari 40 |
| Platform | Google Colab |
| Akselerator | GPU T4 |
| Versi TensorFlow | 2.18.0 |
| Versi Keras | 3.6.0 |
| Versi Python | 3.10 |

---

## Cara Menjalankan

### Prasyarat

- **Akun Google** (untuk akses Colab)
- **Akun Kaggle** dengan kredensial API (`kaggle.json`)
  - Unduh dari: [https://www.kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New Token

### Langkah-langkah

1. **Buka notebook di Google Colab**
   - Upload `cnn-coffee-leaf-diseases-classification.ipynb` ke [Google Colab](https://colab.research.google.com/)
   - Atur runtime ke GPU: `Runtime → Change runtime type → T4 GPU`

2. **Jalankan Sel 1 — Setup & Download Dataset**
   - Saat diminta, upload file `kaggle.json` Anda
   - Sel akan secara otomatis mengunduh dan mengekstrak dataset

3. **Jalankan semua sel secara berurutan**
   ```
   Runtime → Run all  (atau Ctrl+F9)
   ```

4. **Unduh model yang telah dilatih**
   ```python
   from google.colab import files
   files.download('coffee_leaf_model.h5')
   ```

5. **Deploy ke server API**
   - Letakkan `coffee_leaf_model.h5` di project [Kopi Greenhouse Aircontrol API](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) dan jalankan server FastAPI.

---

## Dependensi

| Library | Versi | Kegunaan |
|---|---|---|
| `tensorflow` | 2.18.0 | Framework deep learning utama |
| `keras` | 3.6.0 | API neural network tingkat tinggi |
| `numpy` | 1.26.4 | Komputasi numerik |
| `matplotlib` | 3.7.1 | Visualisasi pelatihan |
| `kaggle` | 1.6.17 | Download dataset via API |
| `h5py` | 3.11.0 | Penyimpanan model dalam format `.h5` |
| `pillow` | 10.4.0 | Pemrosesan gambar |

---

## Repository Terkait

Model ini adalah bagian dari ekosistem **Kopi Greenhouse Aircontrol**:

| Repository | Peran | Deskripsi |
|---|---|---|
| [kopi-greenhouse-aircontrol-api](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-api) | Backend Inferensi AI | Server FastAPI yang memuat model ini dan menyajikan prediksi sebagai REST API |
| [kopi-greenhouse-aircontrol-web](https://github.com/agungkurniawanid/kopi-greenhouse-aircontrol-web) | Dashboard Web | Dashboard Next.js untuk pemantauan greenhouse real-time dan kontrol lingkungan |
| [iqacs-kopi-nursery](https://github.com/agungkurniawanid/iqacs-kopi-nursery) | Aplikasi Mobile | Aplikasi Flutter untuk memindai daun kopi dan menampilkan diagnosis penyakit berbasis AI |

---

## Lisensi

Project ini bersifat open-source untuk tujuan edukasi dan penelitian. Dataset dilisensikan di bawah **CC0 1.0 (Domain Publik)** oleh kontributor Kaggle `gauravduttakiit`. Notebook dan arsitektur model dapat digunakan secara bebas untuk pekerjaan akademik non-komersial.
