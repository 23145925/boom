# /run_reconstruction_analysis.py (最終修正版 v3)
# 描述: 比較 PCA、Harmony 和 HDTree (DMT-EV) 重建數據的批次校正效果。

import os
import scanpy as sc
import numpy as np
import pandas as pd
from dmt_learn import DMTLearn
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import silhouette_score

print("--- 重建數據批次校正分析: START ---")

# --- 1. 參數設定 ---
# --- START: 已修正檔案路徑中的錯字 ---
DATA_PATH = "/root/yxc/Harmony_HDTree/dmtme4cellmerge/try2/data/hcc1395_multicenter/Immune_ALL_human.h5ad"
# --- END: 已修正的部分 ---
OUTPUT_DIR = "output/reconstruction_analysis"
BATCH_KEY = "batch"
LABEL_KEY = "final_annotation"

N_HVG = 8000
N_PCS = 100
DMT_EPOCHS = 400
RANDOM_SEED = 42

# --- 2. 資料載入與統一預處理 ---
print(f"STEP 1: 載入並對資料進行統一預處理...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
# torch.set_float32_matmul_precision('medium') # 已移除此行以確保相容性

adata = sc.read_h5ad(DATA_PATH)
print(f"  > 原始數據: {adata.n_obs} 個細胞, {adata.n_vars} 個基因")

sc.pp.filter_cells(adata, min_genes=50)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e6)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor='seurat_v3')
adata = adata[:, adata.var.highly_variable].copy()
sc.tl.pca(adata, n_comps=N_PCS, svd_solver='arpack')
print(f"  > 預處理完成。原始PCA儲存於 .obsm['X_pca']。")

# --- 3. 執行 Harmony 校正 ---
print("\nSTEP 2: 執行 Harmony 校正...")
try:
    sc.external.pp.harmony_integrate(adata, key=BATCH_KEY, basis='X_pca', adjusted_basis='X_harmony', max_iter_harmony=20)
    print("    ✅ Harmony 完成。結果儲存於 .obsm['X_harmony']。")
except Exception as e:
    print(f"    ❌ Harmony 運行失敗: {e}")

# --- 4. 執行 HDTree (DMT-EV) 的訓練與重建 ---
print("\nSTEP 3: 執行 HDTree (DMT-EV) 的訓練與重建...")
DATA_FOR_DMT = adata.obsm['X_pca']
try:
    dmt = DMTLearn(random_state=RANDOM_SEED, max_epochs=DMT_EPOCHS)
    
    print("  > 正在訓練 HDTree 模型...")
    dmt.fit(DATA_FOR_DMT)
    
    print("  > 正在重建高維數據...")
    reconstructed_data = dmt.reconstruct(DATA_FOR_DMT)
    adata.obsm['X_hdtree_recon'] = reconstructed_data
    print(f"    ✅ HDTree 重建完成。結果儲存於 .obsm['X_hdtree_recon']。")
except Exception as e:
    print(f"    ❌ HDTree 運行失敗: {e}")
    adata.obsm['X_hdtree_recon'] = None

# --- 5. 為每種高維表示計算 UMAP ---
print("\nSTEP 4: 為每種高維表示計算 UMAP 以進行評估...")
methods = {
    "PCA (校正前)": "X_pca",
    "Harmony": "X_harmony",
    "HDTree (重建後)": "X_hdtree_recon" 
}
for name, basis in methods.items():
    if basis in adata.obsm and adata.obsm[basis] is not None:
        print(f"  > 正在為 {name} 計算 UMAP...")
        if basis == 'X_hdtree_recon':
            # 為了公平比較，我們將重建的100維數據再次降到30維進行UMAP
            sc.tl.pca(adata, n_comps=30, use_highly_variable=False, svd_solver='arpack', obsm_key_add='_pca_for_recon')
            sc.pp.neighbors(adata, use_rep='X_pca_for_recon', n_neighbors=15, random_state=RANDOM_SEED)
        else:
            sc.pp.neighbors(adata, use_rep=basis, n_neighbors=15, random_state=RANDOM_SEED)
        
        sc.tl.umap(adata, random_state=RANDOM_SEED)
        # 為每個方法儲存獨立的UMAP結果
        adata.obsm[f'X_umap_{basis.split("_")[-1]}'] = adata.obsm['X_umap']

# --- 6. 在 UMAP 結果上計算輪廓係數 ---
print("\nSTEP 5: 在 UMAP 嵌入上計算輪廓係數...")
all_metrics = []
for name, basis_prefix in {"PCA (校正前)": "pca", "Harmony": "harmony", "HDTree (重建後)": "recon"}.items():
    umap_key = f'X_umap_{basis_prefix}'
    if umap_key in adata.obsm:
        print(f"  > 正在為 {name} 計算指標...")
        embedding = adata.obsm[umap_key]
        batch_sil = silhouette_score(embedding, adata.obs[BATCH_KEY])
        celltype_sil = silhouette_score(embedding, adata.obs[LABEL_KEY])
        all_metrics.append({ "方法": name, "批次輪廓係數 (↓越低越好)": batch_sil, "細胞類型輪廓係數 (↑越高越好)": celltype_sil })

metrics_df = pd.DataFrame(all_metrics)
print("\n--- 指標計算結果 ---\n", metrics_df)
metrics_df.to_csv(os.path.join(OUTPUT_DIR, "reconstruction_metrics.csv"), index=False)
print(f"✅ 指標已儲存至: {os.path.join(OUTPUT_DIR, 'reconstruction_metrics.csv')}")

# --- 7. 繪製對比圖 ---
print("\nSTEP 6: 正在繪製視覺化對比圖...")
if not metrics_df.empty:
    # UMAP 視覺化對比圖
    n_methods = len(metrics_df)
    fig, axes = plt.subplots(n_methods, 2, figsize=(14, 6 * n_methods), squeeze=False)
    fig.suptitle('不同方法批次校正效果UMAP對比', fontsize=20)

    for i, row in metrics_df.iterrows():
        method_name = row['方法']
        basis_prefix = {"PCA (校正前)": "pca", "Harmony": "harmony", "HDTree (重建後)": "recon"}[method_name]
        umap_key = f'X_umap_{basis_prefix}'
        
        sc.pl.embedding(adata, basis=umap_key, color=BATCH_KEY, title=f"{method_name}\n(按批次著色)", ax=axes[i, 0], show=False)
        sc.pl.embedding(adata, basis=umap_key, color=LABEL_KEY, title=f"{method_name}\n(按細胞類型著色)", ax=axes[i, 1], show=False, legend_loc='on data', legend_fontsize=6)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    umap_plot_path = os.path.join(OUTPUT_DIR, "comparison_umaps.png")
    plt.savefig(umap_plot_path, dpi=300)
    plt.close()
    print(f"✅ UMAP 對比圖已儲存至: {umap_plot_path}")

    # 指標條形圖對比
    metrics_melted = metrics_df.melt(id_vars="方法", var_name="指標類型", value_name="分數")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('校正效果量化指標對比', fontsize=16)

    sns.barplot(x="方法", y="分數", data=metrics_melted[metrics_melted['指標類型'].str.contains('批次')], ax=axes[0])
    axes[0].set_title('批次混合度 (分數越低，混合越好)')
    axes[0].set_xlabel('')
    axes[0].set_ylabel('批次輪廓係數')
    axes[0].tick_params(axis='x', rotation=15)

    sns.barplot(x="方法", y="分數", data=metrics_melted[metrics_melted['指標類型'].str.contains('細胞類型')], ax=axes[1])
    axes[1].set_title('生物結構保留度 (分數越高，保留越好)')
    axes[1].set_xlabel('')
    axes[1].set_ylabel('細胞類型輪廓係數')
    axes[1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    metrics_plot_path = os.path.join(OUTPUT_DIR, "comparison_metrics_barplot.png")
    plt.savefig(metrics_plot_path, dpi=300)
    plt.close()
    print(f"✅ 指標對比圖已儲存至: {metrics_plot_path}")

print("\n--- 重建數據批次校正分析: DONE ---")