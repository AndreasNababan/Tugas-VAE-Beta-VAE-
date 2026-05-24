# Beta-VAE for Sign Language Digits Reconstruction and Generation

## Deskripsi Project

Project ini merupakan implementasi **Beta-Variational Autoencoder (Beta-VAE)** menggunakan framework PyTorch untuk melakukan:

- Image Reconstruction
- Image Generation
- Latent Space Learning

Model dilatih menggunakan dataset **Sign Language Digits Dataset** yang berisi gambar gesture tangan angka 0–9 dalam bahasa isyarat.

Project ini dibuat untuk memenuhi tugas praktikum Generative AI dengan referensi repository:

https://github.com/AntixK/PyTorch-VAE

---

# Model yang Digunakan

Model yang digunakan adalah:

## Beta-Variational Autoencoder (Beta-VAE)

Beta-VAE merupakan pengembangan dari Variational Autoencoder (VAE) dengan penambahan parameter β pada KL Divergence untuk menghasilkan latent representation yang lebih terstruktur.

Fungsi loss pada Beta-VAE:

\[
\mathcal{L} =
\mathcal{L}_{recon}
+
\beta D_{KL}(q(z|x)\parallel p(z))
\]

---

# Dataset

Dataset yang digunakan:

## Sign Language Digits Dataset

Dataset terdiri dari:
- 10 kelas angka (0–9)
- sekitar 206 gambar per kelas
- total sekitar 2062 gambar

Link dataset:

https://github.com/ardamavi/Sign-Language-Digits-Dataset

Ukuran gambar asli:
- 100 × 100 piksel

Pada preprocessing, seluruh gambar diubah menjadi:
- 64 × 64 piksel

---

# Struktur Project

```bash
project/
│
├── dataset/
│   └── train/
│       ├── 0/
│       ├── 1/
│       ├── 2/
│       ├── 3/
│       ├── 4/
│       ├── 5/
│       ├── 6/
│       ├── 7/
│       ├── 8/
│       └── 9/
│
├── models/
│   └── beta_vae.py
│
├── outputs/
│   ├── reconstructions/
│   ├── samples/
│   └── loss_graph.png
│
├── train.py
├── requirements.txt
└── README.md
```

---

# Installasi

## Clone Repository

```bash
git clone https://github.com/username/repository-name.git
cd repository-name
```

---

# Install Dependency

```bash
pip install -r requirements.txt
```

Atau:

```bash
pip install torch torchvision matplotlib pillow tqdm
```

---

# Menjalankan Program

Jalankan training menggunakan:

```bash
python train.py
```

---

# Hyperparameter

| Hyperparameter | Nilai |
|---|---|
| Image Size | 64 × 64 |
| Batch Size | 32 |
| Learning Rate | 0.0002 |
| Latent Dimension | 128 |
| Epoch | 30 |
| Optimizer | Adam |
| Model | Beta-VAE |
| Beta (β) | 4 |

---

# Arsitektur Model

```text
Input Image
     ↓
Encoder
     ↓
Mean μ dan Log Variance logσ²
     ↓
Reparameterization Trick
     ↓
Latent Vector z
     ↓
Decoder
     ↓
Reconstructed Image
```

---

# Preprocessing Dataset

Tahapan preprocessing yang digunakan:

- Resize image menjadi 64×64
- Convert image menjadi tensor
- Grayscale to RGB
- Normalisasi nilai piksel ke rentang [-1, 1]

Potongan source code preprocessing:

```python
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])
```

---

# Hasil Output

Program akan menghasilkan beberapa output:

## 1. Grafik Loss

```bash
outputs/loss_graph.png
```

Berisi:
- Total Loss
- Reconstruction Loss
- KL Divergence Loss

---

## 2. Hasil Rekonstruksi

```bash
outputs/reconstructions/
```

Berisi hasil:
- Original Image
- Reconstructed Image

pada beberapa epoch training.

---

## 3. Hasil Sampling Latent Space

```bash
outputs/samples/generated.png
```

Berisi gambar baru hasil generate dari latent space.

---

# Hasil Eksperimen

Model berhasil melakukan:
- rekonstruksi gambar gesture tangan,
- mempelajari latent representation,
- menghasilkan gambar baru dari latent space.

Nilai total loss mengalami penurunan dari:

```text
0.1120 → 0.0610
```

selama 30 epoch training.

---

# Kelebihan Model

- Training stabil
- Mampu mempelajari latent space
- Cocok untuk image reconstruction
- Dapat menghasilkan gambar baru

---

# Kekurangan Model

- Hasil gambar masih sedikit blur
- KL Divergence sangat kecil
- Kualitas gambar masih di bawah GAN

---

# Saran Pengembangan

Beberapa pengembangan yang dapat dilakukan:
- menggunakan dataset lebih besar,
- menambah jumlah epoch,
- menggunakan GPU,
- mencoba Conditional VAE,
- mencoba VQ-VAE,
- meningkatkan kualitas decoder.

---

# Author

Kelompok 10 Generative AI

- Nama Anggota 1
- Nama Anggota 2
- Nama Anggota 3

---

# Referensi

- https://github.com/AntixK/PyTorch-VAE
- https://github.com/ardamavi/Sign-Language-Digits-Dataset
- Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes.