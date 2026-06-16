"""
K-Means Clustering — Customer Segmentation (Mall Customers)
============================================================
Script implementasi K-Means Clustering untuk segmentasi pelanggan mall.
Menggunakan dataset Mall Customer Segmentation dari Kaggle.

Dataset: Mall Customer Segmentation (Kaggle - vjchoudhary7)
Task: Unsupervised Learning — Clustering
Use Case: Customer Segmentation di Retail/Mall

Tahapan Pipeline:
1. Load Data & EDA
2. Preprocessing (Feature Selection, Scaling)
3. Menentukan Jumlah Cluster Optimal (Elbow, Silhouette, DBI, CHI)
4. K-Means Clustering
5. Evaluasi & Visualisasi
6. Business Insights / Customer Persona
"""

import pandas as pd
import numpy as np
import os
import warnings
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend untuk menyimpan plot
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# Konfigurasi plot
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


# ============================================================
# 1. LOAD DATA
# ============================================================
def load_data(filepath):
    """
    Memuat dataset dari file CSV.
    
    Parameters:
        filepath (str): Path ke file CSV dataset
        
    Returns:
        pd.DataFrame: DataFrame yang dimuat dari CSV
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File tidak ditemukan: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset berhasil dimuat dari: {filepath}")
    print(f"[INFO] Jumlah baris: {df.shape[0]}, Jumlah kolom: {df.shape[1]}")
    return df


# ============================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
def explore_data(df, output_dir):
    """
    Melakukan eksplorasi data dasar dan menghasilkan visualisasi EDA.
    
    Parameters:
        df (pd.DataFrame): DataFrame yang akan dieksplorasi
        output_dir (str): Direktori untuk menyimpan visualisasi
        
    Returns:
        dict: Dictionary berisi ringkasan EDA
    """
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # --- Info Dataset ---
    print(f"\n--- Shape Dataset ---")
    print(f"Baris: {df.shape[0]}, Kolom: {df.shape[1]}")
    
    # --- Tipe Data ---
    print(f"\n--- Tipe Data ---")
    print(df.dtypes)
    
    # --- Statistik Deskriptif ---
    print(f"\n--- Statistik Deskriptif ---")
    print(df.describe())
    
    # --- Missing Values ---
    missing = df.isnull().sum()
    print(f"\n--- Missing Values ---")
    if missing.sum() == 0:
        print("Tidak ada missing values! Dataset sudah bersih.")
    else:
        print(missing[missing > 0])
    
    # --- Duplikat ---
    duplicates = df.duplicated().sum()
    print(f"\n--- Duplikat ---")
    print(f"Jumlah baris duplikat: {duplicates}")
    
    # --- Distribusi Gender ---
    print(f"\n--- Distribusi Gender ---")
    print(df['Gender'].value_counts())
    print(f"Persentase Female: {(df['Gender'] == 'Female').mean()*100:.1f}%")
    print(f"Persentase Male: {(df['Gender'] == 'Male').mean()*100:.1f}%")
    
    # --- Visualisasi 1: Distribusi Fitur ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Distribusi Fitur — Mall Customer Segmentation', fontsize=16, fontweight='bold')
    
    # Age Distribution
    axes[0, 0].hist(df['Age'], bins=20, color='#3498db', edgecolor='white', alpha=0.85)
    axes[0, 0].set_title('Distribusi Usia (Age)')
    axes[0, 0].set_xlabel('Age')
    axes[0, 0].set_ylabel('Frekuensi')
    axes[0, 0].axvline(df['Age'].mean(), color='#e74c3c', linestyle='--', label=f"Mean: {df['Age'].mean():.1f}")
    axes[0, 0].legend()
    
    # Annual Income Distribution
    axes[0, 1].hist(df['Annual Income (k$)'], bins=20, color='#2ecc71', edgecolor='white', alpha=0.85)
    axes[0, 1].set_title('Distribusi Pendapatan (Annual Income)')
    axes[0, 1].set_xlabel('Annual Income (k$)')
    axes[0, 1].set_ylabel('Frekuensi')
    axes[0, 1].axvline(df['Annual Income (k$)'].mean(), color='#e74c3c', linestyle='--', 
                        label=f"Mean: {df['Annual Income (k$)'].mean():.1f}k$")
    axes[0, 1].legend()
    
    # Spending Score Distribution
    axes[1, 0].hist(df['Spending Score (1-100)'], bins=20, color='#e67e22', edgecolor='white', alpha=0.85)
    axes[1, 0].set_title('Distribusi Skor Pengeluaran (Spending Score)')
    axes[1, 0].set_xlabel('Spending Score (1-100)')
    axes[1, 0].set_ylabel('Frekuensi')
    axes[1, 0].axvline(df['Spending Score (1-100)'].mean(), color='#e74c3c', linestyle='--',
                        label=f"Mean: {df['Spending Score (1-100)'].mean():.1f}")
    axes[1, 0].legend()
    
    # Gender Distribution
    gender_counts = df['Gender'].value_counts()
    colors_gender = ['#e74c3c', '#3498db']
    axes[1, 1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
                    colors=colors_gender, startangle=90, explode=(0.05, 0.05),
                    textprops={'fontsize': 12})
    axes[1, 1].set_title('Distribusi Gender')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_eda_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[INFO] Visualisasi distribusi disimpan: 01_eda_distributions.png")
    
    # --- Visualisasi 2: Correlation Heatmap ---
    fig, ax = plt.subplots(figsize=(10, 8))
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    # Exclude CustomerID from correlation
    corr_cols = [c for c in numerical_cols if c != 'CustomerID']
    corr_matrix = df[corr_cols].corr()
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdYlBu_r', 
                mask=mask, center=0, square=True, linewidths=2,
                cbar_kws={"shrink": 0.8}, ax=ax,
                annot_kws={"size": 14, "fontweight": "bold"})
    ax.set_title('Correlation Heatmap - Fitur Numerik', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Correlation heatmap disimpan: 02_correlation_heatmap.png")
    
    # --- Visualisasi 3: Pairplot ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Scatter Plot Antar Fitur', fontsize=16, fontweight='bold')
    
    axes[0].scatter(df['Age'], df['Annual Income (k$)'], c='#3498db', alpha=0.6, edgecolors='white', s=50)
    axes[0].set_xlabel('Age')
    axes[0].set_ylabel('Annual Income (k$)')
    axes[0].set_title('Age vs Annual Income')
    
    axes[1].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], c='#2ecc71', alpha=0.6, edgecolors='white', s=50)
    axes[1].set_xlabel('Annual Income (k$)')
    axes[1].set_ylabel('Spending Score (1-100)')
    axes[1].set_title('Annual Income vs Spending Score')
    
    axes[2].scatter(df['Age'], df['Spending Score (1-100)'], c='#e67e22', alpha=0.6, edgecolors='white', s=50)
    axes[2].set_xlabel('Age')
    axes[2].set_ylabel('Spending Score (1-100)')
    axes[2].set_title('Age vs Spending Score')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_eda_scatter_plots.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Scatter plots disimpan: 03_eda_scatter_plots.png")
    
    # --- Visualisasi 4: Boxplot ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Boxplot - Deteksi Outlier', fontsize=16, fontweight='bold')
    
    bp1 = axes[0].boxplot(df['Age'], patch_artist=True, boxprops=dict(facecolor='#3498db', alpha=0.7))
    axes[0].set_title('Age')
    axes[0].set_ylabel('Nilai')
    
    bp2 = axes[1].boxplot(df['Annual Income (k$)'], patch_artist=True, boxprops=dict(facecolor='#2ecc71', alpha=0.7))
    axes[1].set_title('Annual Income (k$)')
    
    bp3 = axes[2].boxplot(df['Spending Score (1-100)'], patch_artist=True, boxprops=dict(facecolor='#e67e22', alpha=0.7))
    axes[2].set_title('Spending Score (1-100)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_eda_boxplots.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Boxplots disimpan: 04_eda_boxplots.png")
    
    eda_summary = {
        'shape': df.shape,
        'missing_values': missing[missing > 0].to_dict(),
        'duplicates': duplicates,
        'dtypes': df.dtypes.value_counts().to_dict()
    }
    
    return eda_summary


# ============================================================
# 3. PREPROCESSING
# ============================================================
def preprocess_data(df):
    """
    Melakukan preprocessing data untuk K-Means Clustering.
    
    Strategi:
    - Drop kolom CustomerID (tidak relevan untuk clustering)
    - Encode Gender dengan LabelEncoder (Male=1, Female=0)
    - Feature Selection: Annual Income & Spending Score (fitur utama)
    - Feature Scaling: StandardScaler
    
    Parameters:
        df (pd.DataFrame): DataFrame input
        
    Returns:
        tuple: (df_processed, X_scaled, feature_names, scaler)
    """
    df = df.copy()
    
    print("\n" + "=" * 60)
    print("PREPROCESSING")
    print("=" * 60)
    
    # Drop CustomerID
    if 'CustomerID' in df.columns:
        df.drop(columns=['CustomerID'], inplace=True)
        print(f"[INFO] 'CustomerID': Kolom dihapus (tidak relevan untuk clustering)")
    
    # Encode Gender
    if 'Gender' in df.columns:
        le = LabelEncoder()
        df['Gender_Encoded'] = le.fit_transform(df['Gender'])
        print(f"[INFO] 'Gender': Label Encoding diterapkan {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Feature Selection — menggunakan Annual Income & Spending Score
    # (fitur yang paling relevan untuk customer segmentation)
    feature_cols = ['Annual Income (k$)', 'Spending Score (1-100)']
    X = df[feature_cols].values
    
    print(f"[INFO] Fitur yang digunakan untuk clustering: {feature_cols}")
    
    # Feature Scaling dengan StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"[INFO] StandardScaler diterapkan")
    print(f"[INFO] Shape data setelah preprocessing: {X_scaled.shape}")
    
    return df, X_scaled, feature_cols, scaler


# ============================================================
# 4. MENENTUKAN JUMLAH CLUSTER OPTIMAL
# ============================================================
def find_optimal_k(X_scaled, output_dir, k_range=range(2, 11)):
    """
    Menentukan jumlah cluster optimal menggunakan 4 metode evaluasi.
    
    Metode:
    1. Elbow Method (WCSS / Inertia)
    2. Silhouette Score
    3. Davies-Bouldin Index
    4. Calinski-Harabasz Index
    
    Parameters:
        X_scaled (np.array): Data yang sudah di-scale
        output_dir (str): Direktori output
        k_range (range): Range nilai K yang akan diuji
        
    Returns:
        dict: Dictionary berisi hasil evaluasi untuk setiap K
    """
    print("\n" + "=" * 60)
    print("MENENTUKAN JUMLAH CLUSTER OPTIMAL")
    print("=" * 60)
    
    results = {
        'k': [],
        'inertia': [],
        'silhouette': [],
        'davies_bouldin': [],
        'calinski_harabasz': []
    }
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, max_iter=300, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        
        results['k'].append(k)
        results['inertia'].append(kmeans.inertia_)
        results['silhouette'].append(silhouette_score(X_scaled, labels))
        results['davies_bouldin'].append(davies_bouldin_score(X_scaled, labels))
        results['calinski_harabasz'].append(calinski_harabasz_score(X_scaled, labels))
        
        print(f"  K={k}: Inertia={kmeans.inertia_:.2f}, "
              f"Silhouette={results['silhouette'][-1]:.4f}, "
              f"DBI={results['davies_bouldin'][-1]:.4f}, "
              f"CHI={results['calinski_harabasz'][-1]:.2f}")
    
    # --- Visualisasi: 4 Metrik dalam 1 Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Evaluasi Jumlah Cluster Optimal (K)', fontsize=18, fontweight='bold')
    
    k_list = list(k_range)
    
    # 1. Elbow Method
    axes[0, 0].plot(k_list, results['inertia'], 'bo-', linewidth=2, markersize=8)
    axes[0, 0].set_title('Elbow Method (WCSS / Inertia)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Jumlah Cluster (K)')
    axes[0, 0].set_ylabel('WCSS (Inertia)')
    axes[0, 0].axvline(x=5, color='#e74c3c', linestyle='--', alpha=0.7, label='K optimal = 5')
    axes[0, 0].fill_between([4.5, 5.5], min(results['inertia']), max(results['inertia']), 
                             color='#e74c3c', alpha=0.1)
    axes[0, 0].legend(fontsize=11)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Silhouette Score
    axes[0, 1].plot(k_list, results['silhouette'], 'go-', linewidth=2, markersize=8)
    axes[0, 1].set_title('Silhouette Score (Higher = Better)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Jumlah Cluster (K)')
    axes[0, 1].set_ylabel('Silhouette Score')
    best_sil_k = k_list[np.argmax(results['silhouette'])]
    axes[0, 1].axvline(x=best_sil_k, color='#e74c3c', linestyle='--', alpha=0.7, 
                        label=f'Best K = {best_sil_k}')
    axes[0, 1].legend(fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Davies-Bouldin Index
    axes[1, 0].plot(k_list, results['davies_bouldin'], 'rs-', linewidth=2, markersize=8)
    axes[1, 0].set_title('Davies-Bouldin Index (Lower = Better)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Jumlah Cluster (K)')
    axes[1, 0].set_ylabel('Davies-Bouldin Index')
    best_dbi_k = k_list[np.argmin(results['davies_bouldin'])]
    axes[1, 0].axvline(x=best_dbi_k, color='#e74c3c', linestyle='--', alpha=0.7,
                        label=f'Best K = {best_dbi_k}')
    axes[1, 0].legend(fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Calinski-Harabasz Index
    axes[1, 1].plot(k_list, results['calinski_harabasz'], 'ms-', linewidth=2, markersize=8)
    axes[1, 1].set_title('Calinski-Harabasz Index (Higher = Better)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Jumlah Cluster (K)')
    axes[1, 1].set_ylabel('Calinski-Harabasz Index')
    best_chi_k = k_list[np.argmax(results['calinski_harabasz'])]
    axes[1, 1].axvline(x=best_chi_k, color='#e74c3c', linestyle='--', alpha=0.7,
                        label=f'Best K = {best_chi_k}')
    axes[1, 1].legend(fontsize=11)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_optimal_k_evaluation.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[INFO] Visualisasi evaluasi K disimpan: 05_optimal_k_evaluation.png")
    
    # Ringkasan
    print(f"\n--- Ringkasan Optimal K ---")
    print(f"  Elbow Method        : K = 5 (visual elbow point)")
    print(f"  Best Silhouette     : K = {best_sil_k} (score = {max(results['silhouette']):.4f})")
    print(f"  Best Davies-Bouldin : K = {best_dbi_k} (score = {min(results['davies_bouldin']):.4f})")
    print(f"  Best Calinski-Harabasz: K = {best_chi_k} (score = {max(results['calinski_harabasz']):.2f})")
    print(f"\n  >>> KEPUTUSAN: Menggunakan K = 5 (konsensus Elbow + validasi metrik)")
    
    return results


# ============================================================
# 5. K-MEANS CLUSTERING
# ============================================================
def perform_clustering(X_scaled, df, n_clusters=5):
    """
    Menjalankan K-Means Clustering dengan K optimal.
    
    Parameters:
        X_scaled (np.array): Data yang sudah di-scale
        df (pd.DataFrame): DataFrame asli
        n_clusters (int): Jumlah cluster
        
    Returns:
        tuple: (kmeans_model, labels, df_clustered)
    """
    print("\n" + "=" * 60)
    print(f"K-MEANS CLUSTERING (K = {n_clusters})")
    print("=" * 60)
    
    # Fit K-Means
    kmeans = KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        n_init=10,
        max_iter=300,
        random_state=42
    )
    labels = kmeans.fit_predict(X_scaled)
    
    # Assign labels ke dataframe
    df_clustered = df.copy()
    df_clustered['Cluster'] = labels
    
    # Evaluasi
    sil_score = silhouette_score(X_scaled, labels)
    dbi_score = davies_bouldin_score(X_scaled, labels)
    chi_score = calinski_harabasz_score(X_scaled, labels)
    
    print(f"\n[INFO] K-Means berhasil dijalankan!")
    print(f"[INFO] Jumlah cluster: {n_clusters}")
    print(f"[INFO] Inertia (WCSS): {kmeans.inertia_:.2f}")
    print(f"[INFO] Silhouette Score: {sil_score:.4f}")
    print(f"[INFO] Davies-Bouldin Index: {dbi_score:.4f}")
    print(f"[INFO] Calinski-Harabasz Index: {chi_score:.2f}")
    
    print(f"\n--- Distribusi Cluster ---")
    cluster_dist = df_clustered['Cluster'].value_counts().sort_index()
    for cluster_id, count in cluster_dist.items():
        pct = count / len(df_clustered) * 100
        print(f"  Cluster {cluster_id}: {count} pelanggan ({pct:.1f}%)")
    
    return kmeans, labels, df_clustered


# ============================================================
# 6. VISUALISASI HASIL CLUSTERING
# ============================================================
def visualize_clusters(X_scaled, df_clustered, kmeans, feature_cols, output_dir):
    """
    Membuat visualisasi lengkap hasil clustering.
    
    Visualisasi:
    1. Scatter plot 2D (Income vs Spending Score) dengan cluster + centroid
    2. PCA 2D visualization
    3. Cluster distribution (bar chart)
    4. Boxplot per cluster
    5. Silhouette visualization
    
    Parameters:
        X_scaled (np.array): Data yang sudah di-scale
        df_clustered (pd.DataFrame): DataFrame dengan label cluster
        kmeans: Model KMeans yang sudah di-fit
        feature_cols (list): Nama fitur
        output_dir (str): Direktori output
    """
    print("\n" + "=" * 60)
    print("VISUALISASI HASIL CLUSTERING")
    print("=" * 60)
    
    labels = df_clustered['Cluster'].values
    n_clusters = len(np.unique(labels))
    
    # Warna cluster yang distinctive
    cluster_colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6',
                      '#1abc9c', '#e67e22', '#34495e', '#16a085', '#c0392b']
    
    # Nama persona untuk setiap cluster
    persona_names = {
        0: 'Careful',
        1: 'Standard', 
        2: 'Target',
        3: 'Careless',
        4: 'Sensible'
    }
    
    # --- Visualisasi 1: Scatter Plot 2D (Fitur Asli) ---
    fig, ax = plt.subplots(figsize=(14, 10))
    
    for i in range(n_clusters):
        mask = labels == i
        ax.scatter(
            df_clustered.loc[mask, 'Annual Income (k$)'],
            df_clustered.loc[mask, 'Spending Score (1-100)'],
            c=cluster_colors[i],
            label=f'Cluster {i} - {persona_names.get(i, "")}',
            s=100, alpha=0.7, edgecolors='white', linewidths=1.5
        )
    
    # Plot centroids (konversi balik dari scaled ke original)
    centroids_original = kmeans.cluster_centers_
    # Inverse transform centroids
    from sklearn.preprocessing import StandardScaler
    scaler_temp = StandardScaler()
    scaler_temp.fit(df_clustered[feature_cols].values)
    centroids_inv = scaler_temp.inverse_transform(centroids_original)
    
    ax.scatter(centroids_inv[:, 0], centroids_inv[:, 1],
               c='black', marker='X', s=300, linewidths=2,
               edgecolors='white', label='Centroid', zorder=5)
    
    ax.set_title('K-Means Clustering - Customer Segmentation\n(Annual Income vs Spending Score)',
                  fontsize=16, fontweight='bold')
    ax.set_xlabel('Annual Income (k$)', fontsize=14)
    ax.set_ylabel('Spending Score (1-100)', fontsize=14)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_cluster_scatter.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Scatter plot cluster disimpan: 06_cluster_scatter.png")
    
    # --- Visualisasi 2: PCA 2D ---
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    for i in range(n_clusters):
        mask = labels == i
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=cluster_colors[i],
                   label=f'Cluster {i} — {persona_names.get(i, "")}',
                   s=100, alpha=0.7, edgecolors='white', linewidths=1.5)
    
    # PCA centroids
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
               c='black', marker='X', s=300, linewidths=2,
               edgecolors='white', label='Centroid', zorder=5)
    
    explained_var = pca.explained_variance_ratio_
    ax.set_title(f'PCA Visualization - K-Means Clustering\n'
                  f'(PC1: {explained_var[0]*100:.1f}% var, PC2: {explained_var[1]*100:.1f}% var)',
                  fontsize=16, fontweight='bold')
    ax.set_xlabel(f'Principal Component 1 ({explained_var[0]*100:.1f}%)', fontsize=14)
    ax.set_ylabel(f'Principal Component 2 ({explained_var[1]*100:.1f}%)', fontsize=14)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_cluster_pca.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] PCA visualization disimpan: 07_cluster_pca.png")
    
    # --- Visualisasi 3: Cluster Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Distribusi Cluster', fontsize=16, fontweight='bold')
    
    cluster_counts = df_clustered['Cluster'].value_counts().sort_index()
    
    # Bar chart
    bars = axes[0].bar(cluster_counts.index, cluster_counts.values, 
                        color=[cluster_colors[i] for i in cluster_counts.index],
                        edgecolor='white', linewidth=2)
    for bar, count in zip(bars, cluster_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                     f'{count}\n({count/len(df_clustered)*100:.1f}%)',
                     ha='center', va='bottom', fontweight='bold', fontsize=11)
    axes[0].set_xlabel('Cluster')
    axes[0].set_ylabel('Jumlah Pelanggan')
    axes[0].set_title('Jumlah Pelanggan per Cluster')
    axes[0].set_xticks(cluster_counts.index)
    
    # Pie chart
    axes[1].pie(cluster_counts.values, 
                labels=[f'Cluster {i}\n({persona_names.get(i, "")})' for i in cluster_counts.index],
                autopct='%1.1f%%',
                colors=[cluster_colors[i] for i in cluster_counts.index],
                startangle=90, explode=[0.05]*n_clusters,
                textprops={'fontsize': 11})
    axes[1].set_title('Proporsi Pelanggan per Cluster')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '08_cluster_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Distribusi cluster disimpan: 08_cluster_distribution.png")
    
    # --- Visualisasi 4: Boxplot per Cluster ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Distribusi Fitur per Cluster (Boxplot)', fontsize=16, fontweight='bold')
    
    features_to_plot = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    
    for idx, feature in enumerate(features_to_plot):
        data_by_cluster = [df_clustered[df_clustered['Cluster'] == c][feature].values 
                           for c in range(n_clusters)]
        bp = axes[idx].boxplot(data_by_cluster, patch_artist=True,
                                labels=[f'C{i}' for i in range(n_clusters)])
        for patch, color_idx in zip(bp['boxes'], range(n_clusters)):
            patch.set_facecolor(cluster_colors[color_idx])
            patch.set_alpha(0.7)
        axes[idx].set_title(feature, fontsize=13, fontweight='bold')
        axes[idx].set_xlabel('Cluster')
        axes[idx].set_ylabel('Nilai')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '09_cluster_boxplots.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Boxplots per cluster disimpan: 09_cluster_boxplots.png")
    
    # --- Visualisasi 5: Heatmap Rata-rata per Cluster ---
    fig, ax = plt.subplots(figsize=(12, 6))
    
    cluster_means = df_clustered.groupby('Cluster')[features_to_plot].mean()
    
    sns.heatmap(cluster_means.T, annot=True, fmt='.1f', cmap='YlOrRd',
                linewidths=2, ax=ax, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 14, "fontweight": "bold"})
    ax.set_title('Rata-rata Fitur per Cluster (Heatmap)', fontsize=16, fontweight='bold')
    ax.set_xlabel('Cluster', fontsize=14)
    ax.set_ylabel('Fitur', fontsize=14)
    ax.set_xticklabels([f'Cluster {i}\n{persona_names.get(i, "")}' for i in range(n_clusters)],
                        fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '10_cluster_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Heatmap cluster disimpan: 10_cluster_heatmap.png")


# ============================================================
# 7. BUSINESS INSIGHTS / CUSTOMER PERSONA
# ============================================================
def generate_business_insights(df_clustered, output_dir):
    """
    Menghasilkan business insights dan customer persona dari hasil clustering.
    
    Parameters:
        df_clustered (pd.DataFrame): DataFrame dengan label cluster
        output_dir (str): Direktori output
        
    Returns:
        pd.DataFrame: Summary statistik per cluster
    """
    print("\n" + "=" * 60)
    print("BUSINESS INSIGHTS - CUSTOMER PERSONA")
    print("=" * 60)
    
    features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    
    # Hitung statistik per cluster
    cluster_summary = df_clustered.groupby('Cluster').agg(
        Jumlah_Pelanggan=('Age', 'count'),
        Avg_Age=('Age', 'mean'),
        Avg_Income=('Annual Income (k$)', 'mean'),
        Avg_Spending=('Spending Score (1-100)', 'mean'),
        Min_Income=('Annual Income (k$)', 'min'),
        Max_Income=('Annual Income (k$)', 'max'),
        Min_Spending=('Spending Score (1-100)', 'min'),
        Max_Spending=('Spending Score (1-100)', 'max'),
        Female_Count=('Gender', lambda x: (x == 'Female').sum()),
        Male_Count=('Gender', lambda x: (x == 'Male').sum())
    ).round(2)
    
    # Definisi persona berdasarkan karakteristik cluster
    # (Urutan persona mungkin berbeda tergantung hasil clustering)
    persona_definitions = {}
    
    for cluster_id in cluster_summary.index:
        avg_income = cluster_summary.loc[cluster_id, 'Avg_Income']
        avg_spending = cluster_summary.loc[cluster_id, 'Avg_Spending']
        
        if avg_income > 70 and avg_spending > 60:
            persona_definitions[cluster_id] = {
                'name': '[TARGET] Target Customers',
                'desc': 'High Income, High Spending',
                'strategy': 'Premium loyalty program, VIP membership, exclusive product launches, '
                           'personalized recommendations. Fokus retention dan upselling.'
            }
        elif avg_income > 70 and avg_spending < 40:
            persona_definitions[cluster_id] = {
                'name': '[CAREFUL] Careful Customers',
                'desc': 'High Income, Low Spending',
                'strategy': 'Targeted promotions, personalized discounts, engagement campaigns. '
                           'Potensi besar untuk konversi menjadi high spender.'
            }
        elif avg_income < 45 and avg_spending > 60:
            persona_definitions[cluster_id] = {
                'name': '[CARELESS] Careless Customers',
                'desc': 'Low Income, High Spending',
                'strategy': 'Budget-friendly bundling, installment plans, cashback programs. '
                           'Monitor credit risk, tawarkan value deals.'
            }
        elif avg_income < 45 and avg_spending < 40:
            persona_definitions[cluster_id] = {
                'name': '[SENSIBLE] Sensible Customers',
                'desc': 'Low Income, Low Spending',
                'strategy': 'Seasonal promotions, flash sales, basic loyalty points. '
                           'Fokus cost-effective engagement, jangan over-invest.'
            }
        else:
            persona_definitions[cluster_id] = {
                'name': '[STANDARD] Standard Customers',
                'desc': 'Average Income, Average Spending',
                'strategy': 'General promotions, referral programs, mid-tier loyalty. '
                           'Segmen terbesar - potensi untuk di-upgrade ke premium.'
            }
    
    # Print persona details
    for cluster_id in sorted(persona_definitions.keys()):
        persona = persona_definitions[cluster_id]
        stats = cluster_summary.loc[cluster_id]
        
        print(f"\n{'-' * 50}")
        print(f"  CLUSTER {cluster_id}: {persona['name']}")
        print(f"  {persona['desc']}")
        print(f"{'-' * 50}")
        print(f"  [*] Jumlah Pelanggan : {int(stats['Jumlah_Pelanggan'])} "
              f"({stats['Jumlah_Pelanggan']/len(df_clustered)*100:.1f}%)")
        print(f"  [*] Rata-rata Usia   : {stats['Avg_Age']:.1f} tahun")
        print(f"  [*] Rata-rata Income : {stats['Avg_Income']:.1f} k$")
        print(f"  [*] Rata-rata Spending: {stats['Avg_Spending']:.1f}")
        print(f"  [*] Female: {int(stats['Female_Count'])}, Male: {int(stats['Male_Count'])}")
        print(f"  [*] Strategi Marketing: {persona['strategy']}")
    
    # --- Visualisasi: Business Insights Summary ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle('Business Insights - Customer Persona Summary', fontsize=18, fontweight='bold')
    
    cluster_colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6']
    
    # Grouped bar chart: Income vs Spending per Cluster
    x = np.arange(len(cluster_summary))
    width = 0.35
    
    bars1 = axes[0].bar(x - width/2, cluster_summary['Avg_Income'], width,
                         label='Avg Income (k$)', color='#3498db', edgecolor='white', linewidth=1.5)
    bars2 = axes[0].bar(x + width/2, cluster_summary['Avg_Spending'], width,
                         label='Avg Spending Score', color='#e74c3c', edgecolor='white', linewidth=1.5)
    
    axes[0].set_xlabel('Cluster', fontsize=13)
    axes[0].set_ylabel('Nilai', fontsize=13)
    axes[0].set_title('Perbandingan Rata-rata Income vs Spending per Cluster', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'C{i}\n{persona_definitions[i]["name"].split(" ", 1)[-1]}' 
                              for i in cluster_summary.index], fontsize=9)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{height:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Scatter: Income vs Spending with cluster labels
    for i in cluster_summary.index:
        axes[1].scatter(cluster_summary.loc[i, 'Avg_Income'],
                        cluster_summary.loc[i, 'Avg_Spending'],
                        c=cluster_colors[i], s=cluster_summary.loc[i, 'Jumlah_Pelanggan'] * 8,
                        alpha=0.7, edgecolors='black', linewidths=2,
                        label=f'C{i}: {persona_definitions[i]["name"]}', zorder=5)
        axes[1].annotate(f'C{i}\n({int(cluster_summary.loc[i, "Jumlah_Pelanggan"])} customers)',
                         (cluster_summary.loc[i, 'Avg_Income'], cluster_summary.loc[i, 'Avg_Spending']),
                         textcoords="offset points", xytext=(15, 10), fontsize=10,
                         fontweight='bold',
                         arrowprops=dict(arrowstyle='->', color='gray'))
    
    axes[1].set_xlabel('Avg Annual Income (k$)', fontsize=13)
    axes[1].set_ylabel('Avg Spending Score', fontsize=13)
    axes[1].set_title('Customer Persona Map\n(ukuran bubble = jumlah pelanggan)',
                       fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=9, loc='lower right', framealpha=0.9)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '11_business_insights.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[INFO] Business insights disimpan: 11_business_insights.png")
    
    # Simpan summary ke CSV
    summary_path = os.path.join(output_dir, 'cluster_summary.csv')
    
    # Tambahkan kolom persona
    cluster_summary['Persona'] = [persona_definitions[i]['name'] for i in cluster_summary.index]
    cluster_summary['Deskripsi'] = [persona_definitions[i]['desc'] for i in cluster_summary.index]
    cluster_summary['Strategi_Marketing'] = [persona_definitions[i]['strategy'] for i in cluster_summary.index]
    
    cluster_summary.to_csv(summary_path)
    print(f"[INFO] Cluster summary disimpan: cluster_summary.csv")
    
    return cluster_summary


# ============================================================
# 8. SAVE RESULTS
# ============================================================
def save_results(df_clustered, output_dir):
    """
    Menyimpan hasil clustering ke file CSV.
    
    Parameters:
        df_clustered (pd.DataFrame): DataFrame dengan label cluster
        output_dir (str): Direktori output
    """
    print("\n" + "=" * 60)
    print("SAVE RESULTS")
    print("=" * 60)
    
    output_path = os.path.join(output_dir, 'clustered_customers.csv')
    df_clustered.to_csv(output_path, index=False)
    
    print(f"[INFO] Data hasil clustering disimpan ke: {output_path}")
    print(f"[INFO] Shape: {df_clustered.shape}")
    print(f"[INFO] Kolom: {list(df_clustered.columns)}")


# ============================================================
# FULL PIPELINE
# ============================================================
def run_pipeline(input_path, output_dir, n_clusters=5):
    """
    Pipeline K-Means Clustering lengkap.
    
    Tahapan:
    1. Load Data
    2. EDA (Exploratory Data Analysis)
    3. Preprocessing (Feature Selection, Scaling)
    4. Menentukan K Optimal (Elbow, Silhouette, DBI, CHI)
    5. K-Means Clustering
    6. Visualisasi Hasil
    7. Business Insights / Customer Persona
    8. Save Results
    
    Parameters:
        input_path (str): Path ke file CSV dataset
        output_dir (str): Direktori untuk menyimpan output
        n_clusters (int): Jumlah cluster (default=5)
    """
    print("=" * 60)
    print("K-MEANS CLUSTERING PIPELINE")
    print("Customer Segmentation - Mall Customers Dataset (Kaggle)")
    print("=" * 60)
    
    # Buat output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Load Data
    df = load_data(input_path)
    
    # Step 2: EDA
    eda_summary = explore_data(df, output_dir)
    
    # Step 3: Preprocessing
    df_processed, X_scaled, feature_cols, scaler = preprocess_data(df)
    
    # Step 4: Menentukan K Optimal
    eval_results = find_optimal_k(X_scaled, output_dir)
    
    # Step 5: K-Means Clustering
    kmeans, labels, df_clustered = perform_clustering(X_scaled, df_processed, n_clusters)
    
    # Step 6: Visualisasi
    visualize_clusters(X_scaled, df_clustered, kmeans, feature_cols, output_dir)
    
    # Step 7: Business Insights
    cluster_summary = generate_business_insights(df_clustered, output_dir)
    
    # Step 8: Save Results
    save_results(df_clustered, output_dir)
    
    # Final Summary
    print("\n" + "=" * 60)
    print("PIPELINE SELESAI")
    print("=" * 60)
    print(f"[INFO] Dataset: Mall Customer Segmentation (Kaggle)")
    print(f"[INFO] Jumlah data: {df.shape[0]} pelanggan")
    print(f"[INFO] Jumlah cluster: {n_clusters}")
    print(f"[INFO] Silhouette Score: {silhouette_score(X_scaled, labels):.4f}")
    print(f"[INFO] Output directory: {output_dir}")
    print(f"[INFO] Files generated:")
    
    for f in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, f)
        size = os.path.getsize(fpath)
        print(f"  [>] {f} ({size:,} bytes)")
    
    return df_clustered, kmeans, cluster_summary


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    # Path relatif dari lokasi script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    input_path = os.path.join(script_dir, "data", "Mall_Customers.csv")
    output_dir = os.path.join(script_dir, "output")
    
    # Jalankan pipeline K-Means Clustering
    df_clustered, kmeans, cluster_summary = run_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        n_clusters=5
    )
    
    # Preview hasil
    print("\n--- Preview Data dengan Cluster Label (5 baris pertama) ---")
    print(df_clustered.head(10))
    
    print("\n--- Cluster Summary ---")
    print(cluster_summary[['Jumlah_Pelanggan', 'Avg_Income', 'Avg_Spending', 'Persona']])
