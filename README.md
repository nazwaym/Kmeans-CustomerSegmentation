# K-Means Clustering untuk Customer Segmentation

Project ini mengimplementasikan algoritma **K-Means Clustering** untuk melakukan segmentasi pelanggan mall berdasarkan dataset `Mall_Customers.csv`. Tujuan utamanya adalah membagi pelanggan ke beberapa kelompok berdasarkan pola **Annual Income** dan **Spending Score**, lalu menerjemahkan hasil cluster menjadi insight bisnis yang mudah dipakai untuk strategi marketing.

## Status Implementasi
Pipeline selesai sampai tahap akhir dan menghasilkan:

- 5 cluster pelanggan.
- 11 visualisasi dalam format PNG.
- 1 file hasil data pelanggan dengan label cluster.
- 1 file ringkasan statistik dan persona tiap cluster.

Metrik hasil akhir model:

| Metrik | Nilai |
|---|---:|
| Jumlah data | 200 pelanggan |
| Jumlah cluster | 5 |
| Inertia / WCSS | 65.65 |
| Silhouette Score | 0.5543 |
| Davies-Bouldin Index | 0.5731 |
| Calinski-Harabasz Index | 248.28 |

Interpretasi singkat: model berhasil membentuk segmentasi yang cukup jelas. Nilai Silhouette Score `0.5543` menunjukkan cluster memiliki pemisahan yang cukup baik untuk kasus customer segmentation berbasis dua fitur utama.

## Dataset

Dataset yang digunakan berada di:

```text
data/Mall_Customers.csv
```

Sumber dataset:

[Mall Customer Segmentation Data - Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-r)

Detail dataset:

| Kolom | Deskripsi |
|---|---|
| `CustomerID` | ID unik pelanggan |
| `Gender` | Jenis kelamin pelanggan |
| `Age` | Usia pelanggan |
| `Annual Income (k$)` | Pendapatan tahunan dalam ribu dollar |
| `Spending Score (1-100)` | Skor pengeluaran pelanggan |

Kondisi data:

- Jumlah baris: 200
- Jumlah kolom awal: 5
- Missing value: tidak ada
- Duplikasi data: tidak ada
- Distribusi gender: 113 Female dan 87 Male

## Cara Implementasi K-Means

Implementasi utama ada di file:

```text
kmeans_clustering.py
```

Alur implementasinya sebagai berikut.

### 1. Load Data

Program membaca dataset dari folder `data` menggunakan `pandas`.

```python
df = pd.read_csv(filepath)
```

Data yang dibaca memiliki 200 baris dan 5 kolom.

### 2. Exploratory Data Analysis

Tahap EDA digunakan untuk memahami struktur data sebelum clustering. Script mengecek:

- Shape dataset.
- Tipe data.
- Statistik deskriptif.
- Missing value.
- Data duplikat.
- Distribusi gender.
- Distribusi usia, income, dan spending score.
- Korelasi antar fitur numerik.

Output visualisasi EDA disimpan ke folder `output`.

### 3. Preprocessing

Tahapan preprocessing yang dilakukan:

| Tahap | Implementasi |
|---|---|
| Drop kolom | `CustomerID` dihapus karena hanya identifier |
| Encoding | `Gender` diubah menjadi angka dengan `LabelEncoder` |
| Feature selection | Model memakai `Annual Income (k$)` dan `Spending Score (1-100)` |
| Scaling | Data dinormalisasi dengan `StandardScaler` |

Fitur utama yang dipakai untuk clustering:

```python
feature_cols = ['Annual Income (k$)', 'Spending Score (1-100)']
```

Alasan pemilihan fitur tersebut: segmentasi pelanggan mall paling mudah dibaca dari hubungan antara kemampuan ekonomi pelanggan dan perilaku belanjanya.

### 4. Menentukan Jumlah Cluster Optimal

Script menguji nilai K dari 2 sampai 10 menggunakan beberapa metrik:

| Metode | Tujuan |
|---|---|
| Elbow Method | Melihat titik penurunan inertia yang mulai melambat |
| Silhouette Score | Mengukur seberapa baik pemisahan antar cluster |
| Davies-Bouldin Index | Mengukur kedekatan antar cluster, makin rendah makin baik |
| Calinski-Harabasz Index | Mengukur kepadatan dan pemisahan cluster |

Hasil evaluasi menunjukkan:

| K | Inertia | Silhouette | DBI | CHI |
|---:|---:|---:|---:|---:|
| 2 | 269.69 | 0.3213 | 1.2668 | 95.67 |
| 3 | 157.70 | 0.4666 | 0.7165 | 151.33 |
| 4 | 108.95 | 0.4937 | 0.7101 | 174.53 |
| 5 | 65.65 | 0.5543 | 0.5731 | 248.28 |
| 6 | 55.13 | 0.5395 | 0.6552 | 242.72 |
| 7 | 45.40 | 0.5313 | 0.6932 | 251.25 |
| 8 | 37.31 | 0.4528 | 0.7622 | 266.61 |
| 9 | 32.46 | 0.4566 | 0.7641 | 270.33 |
| 10 | 30.05 | 0.4426 | 0.7949 | 259.89 |

Keputusan akhir menggunakan **K = 5**, karena:

- Elbow Method menunjukkan titik siku di sekitar K=5.
- Silhouette Score terbaik ada di K=5.
- Davies-Bouldin Index terbaik ada di K=5.
- CHI memang paling tinggi di K=9, tetapi K=5 lebih sederhana dan lebih mudah diinterpretasikan untuk kebutuhan segmentasi bisnis.

### 5. Training Model K-Means

Model dibuat dengan konfigurasi:

```python
KMeans(
    n_clusters=5,
    init='k-means++',
    n_init=10,
    max_iter=300,
    random_state=42
)
```

Setelah model dijalankan, setiap pelanggan diberi label cluster pada kolom baru:

```text
Cluster
```

### 6. Visualisasi dan Business Insight

Script membuat visualisasi hasil clustering, termasuk:

- Scatter plot income vs spending score.
- Visualisasi PCA.
- Distribusi jumlah pelanggan per cluster.
- Boxplot fitur per cluster.
- Heatmap rata-rata fitur per cluster.
- Ringkasan business insight.

## Hasil Akhir Segmentasi

Hasil akhir membagi pelanggan menjadi 5 segmen berikut.

| Cluster | Jumlah | Persentase | Avg Age | Avg Income | Avg Spending | Persona |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 81 | 40.5% | 42.72 | 55.30 | 49.52 | Standard Customers |
| 1 | 39 | 19.5% | 32.69 | 86.54 | 82.13 | Target Customers |
| 2 | 22 | 11.0% | 25.27 | 25.77 | 79.36 | Careless Customers |
| 3 | 35 | 17.5% | 41.11 | 88.20 | 17.11 | Careful Customers |
| 4 | 23 | 11.5% | 45.22 | 26.35 | 20.91 | Sensible Customers |

### Interpretasi Tiap Cluster

**Cluster 0 - Standard Customers**

Pelanggan dengan income dan spending score rata-rata. Ini adalah cluster terbesar, berisi 81 pelanggan atau 40.5% dari dataset. Strategi yang cocok adalah promosi umum, referral program, dan loyalty program level menengah.

**Cluster 1 - Target Customers**

Pelanggan dengan income tinggi dan spending tinggi. Ini adalah segmen paling bernilai karena memiliki daya beli dan minat belanja yang sama-sama tinggi. Strategi yang cocok adalah VIP membership, premium loyalty, exclusive launch, dan personalized recommendation.

**Cluster 2 - Careless Customers**

Pelanggan dengan income rendah tetapi spending tinggi. Mereka aktif berbelanja walaupun pendapatannya relatif rendah. Strategi yang cocok adalah bundling hemat, cashback, promo value deal, dan opsi cicilan.

**Cluster 3 - Careful Customers**

Pelanggan dengan income tinggi tetapi spending rendah. Mereka punya potensi belanja besar, tetapi belum banyak mengeluarkan uang. Strategi yang cocok adalah targeted promotion, personalized discount, dan campaign yang meningkatkan engagement.

**Cluster 4 - Sensible Customers**

Pelanggan dengan income rendah dan spending rendah. Segmen ini lebih sensitif terhadap harga. Strategi yang cocok adalah seasonal sale, flash sale, dan basic loyalty point.

## Output Project

Semua hasil disimpan di folder:

```text
output/
```

Daftar output:

| File | Isi |
|---|---|
| `01_eda_distributions.png` | Distribusi Age, Annual Income, Spending Score, dan Gender |
| `02_correlation_heatmap.png` | Korelasi fitur numerik |
| `03_eda_scatter_plots.png` | Scatter plot antar fitur |
| `04_eda_boxplots.png` | Boxplot untuk melihat sebaran dan outlier |
| `05_optimal_k_evaluation.png` | Evaluasi K dengan Elbow, Silhouette, DBI, dan CHI |
| `06_cluster_scatter.png` | Hasil cluster pada Income vs Spending Score |
| `07_cluster_pca.png` | Visualisasi cluster dengan PCA |
| `08_cluster_distribution.png` | Distribusi jumlah pelanggan per cluster |
| `09_cluster_boxplots.png` | Boxplot fitur berdasarkan cluster |
| `10_cluster_heatmap.png` | Rata-rata fitur tiap cluster |
| `11_business_insights.png` | Ringkasan insight bisnis |
| `clustered_customers.csv` | Dataset pelanggan dengan label cluster |
| `cluster_summary.csv` | Ringkasan statistik dan persona tiap cluster |

## Struktur Project

```text
k-means/
|-- data/
|   `-- Mall_Customers.csv
|-- output/
|   |-- 01_eda_distributions.png
|   |-- 02_correlation_heatmap.png
|   |-- 03_eda_scatter_plots.png
|   |-- 04_eda_boxplots.png
|   |-- 05_optimal_k_evaluation.png
|   |-- 06_cluster_scatter.png
|   |-- 07_cluster_pca.png
|   |-- 08_cluster_distribution.png
|   |-- 09_cluster_boxplots.png
|   |-- 10_cluster_heatmap.png
|   |-- 11_business_insights.png
|   |-- clustered_customers.csv
|   `-- cluster_summary.csv
|-- kmeans_clustering.ipynb
|-- kmeans_clustering.py
|-- requirements.txt
`-- README.md
```

## Cara Menjalankan Project

### 1. Install dependency

```bash
pip install -r requirements.txt
```

### 2. Jalankan script

```bash
python kmeans_clustering.py
```

### 3. Cek hasil

Buka folder `output/` untuk melihat hasil visualisasi dan file CSV.

File yang paling penting:

- `output/clustered_customers.csv`: data pelanggan yang sudah memiliki label cluster.
- `output/cluster_summary.csv`: ringkasan hasil segmentasi dan rekomendasi strategi marketing.
- `output/06_cluster_scatter.png`: visualisasi utama hasil K-Means.
- `output/11_business_insights.png`: ringkasan insight bisnis.

## Kesimpulan

Implementasi K-Means pada project customer segmentation ini **berhasil**. Model membagi 200 pelanggan menjadi 5 cluster yang dapat diinterpretasikan secara bisnis:

- Standard Customers: pelanggan umum/rata-rata.
- Target Customers: pelanggan terbaik dengan income dan spending tinggi.
- Careless Customers: income rendah tetapi spending tinggi.
- Careful Customers: income tinggi tetapi spending rendah.
- Sensible Customers: income dan spending rendah.

Hasil akhir yang paling bernilai untuk keputusan bisnis adalah cluster **Target Customers** dan **Careful Customers**. Target Customers cocok diprioritaskan untuk retention dan upselling, sedangkan Careful Customers punya potensi besar untuk dikonversi menjadi pelanggan dengan spending lebih tinggi.
