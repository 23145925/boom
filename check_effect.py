# hcc1395_harmony_comparison.py
# --- HCC1395数据集批次校正对比分析程序 ---

import os
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib
import urllib.request
import gzip
import tarfile
import warnings
import subprocess
import argparse
from sklearn.metrics import silhouette_score

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

def load_data(data_path):
    """直接加载指定路径的数据文件"""
    try:
        print(f"📦 正在加载本地数据集: {data_path}")
        adata = sc.read_h5ad(data_path)
        print(f"✅ 数据加载成功: {adata.shape}")
        
        if 'final_annotation' in adata.obs.columns:
            adata.obs['celltype'] = adata.obs['final_annotation'].astype('category')
            print("💡 已将 'final_annotation' 映射为 'celltype' 键")
        
        if 'chemistry' in adata.obs.columns:
            adata.obs['platform'] = adata.obs['chemistry'].astype('category')
            print("💡 已将 'chemistry' 映射为 'platform' 键")

        if 'study' in adata.obs.columns:
            adata.obs['center'] = adata.obs['study'].astype('category')
            print("💡 已将 'study' 映射为 'center' 键")
        
        if 'batch' not in adata.obs.columns and 'platform' in adata.obs.columns:
            adata.obs['batch'] = adata.obs['platform'].astype('category')
            print("💡 未找到'batch'键，使用'platform'作为'batch'键")
        
        for key in ['batch', 'celltype', 'platform', 'center']:
            if key in adata.obs.columns:
                adata.obs[key] = adata.obs[key].astype('category')

        return adata
    except FileNotFoundError:
        print(f"❌ 错误: 未找到文件 '{data_path}'。请检查路径。")
        return None
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None

def preprocess(adata):
    """预处理HCC1395数据集，保留批次效应"""
    if adata is None:
        return None
        
    print(f"\n🔬 预处理HCC1395数据集...")
    
    initial_shape = adata.shape
    sc.pp.filter_genes(adata, min_cells=5)
    sc.pp.filter_cells(adata, min_genes=500)
    print(f"   过滤后数据形状: {initial_shape} -> {adata.shape}")

    if adata.n_obs == 0 or adata.n_vars == 0:
        print("❌ 预处理后数据为空，请检查过滤参数！")
        return None
        
    if adata.X.max() > 100:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    
    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5, n_top_genes=2500)
    adata.raw = adata
    adata = adata[:, adata.var.highly_variable]
    
    print("⚠️  已移除 Z-score 标准化，以保留批次效应")
    sc.tl.pca(adata, n_comps=50)
    
    print(f"   预处理后: {adata.shape}")
    return adata

def run_harmony_integration(adata, batch_key):
    """运行Harmony进行批次校正"""
    print(f"\n✨ 运行Harmony进行批次校正...")
    
    adata_harmony = adata.copy()
    
    sc.external.pp.harmony_integrate(
        adata_harmony, 
        key=batch_key, 
        basis='X_pca', 
        adjusted_basis='X_harmony'
    )
    
    print("✅ Harmony校正完成")
    return adata_harmony

def create_comparison_plots(adata_original, adata_harmony, batch_key, label_key, output_dir):
    """创建对比可视化图"""
    print(f"\n🎨 创建对比可视化...")
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算UMAP
    sc.pp.neighbors(adata_original, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata_original)
    
    sc.pp.neighbors(adata_harmony, use_rep='X_harmony', n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata_harmony, init_pos=adata_original.obsm['X_umap']) # 使用原始UMAP初始化
    
    # 计算指标
    umap_data_orig = adata_original.obsm['X_umap']
    batch_sil_orig = silhouette_score(umap_data_orig, adata_original.obs[batch_key])
    celltype_sil_orig = silhouette_score(umap_data_orig, adata_original.obs[label_key])
    
    umap_data_harm = adata_harmony.obsm['X_umap']
    batch_sil_harm = silhouette_score(umap_data_harm, adata_harmony.obs[batch_key])
    celltype_sil_harm = silhouette_score(umap_data_harm, adata_harmony.obs[label_key])

    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle('预处理 vs Harmony批次校正', fontsize=18, fontweight='bold')
    
    # 原始数据图
    sc.pl.umap(adata_original, color=batch_key, ax=axes[0, 0], show=False,
               title=f'原始数据 (按批次着色) | ASW: {batch_sil_orig:.4f}',
               frameon=False, s=8, legend_loc='on data')
    sc.pl.umap(adata_original, color=label_key, ax=axes[0, 1], show=False,
               title=f'原始数据 (按细胞类型着色) | ASW: {celltype_sil_orig:.4f}',
               frameon=False, s=8, legend_loc='on data')

    # Harmony校正后数据图
    sc.pl.umap(adata_harmony, color=batch_key, ax=axes[1, 0], show=False,
               title=f'Harmony校正 (按批次着色) | ASW: {batch_sil_harm:.4f}',
               frameon=False, s=8, legend_loc='on data')
    sc.pl.umap(adata_harmony, color=label_key, ax=axes[1, 1], show=False,
               title=f'Harmony校正 (按细胞类型着色) | ASW: {celltype_sil_harm:.4f}',
               frameon=False, s=8, legend_loc='on data')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    plot_path = os.path.join(output_dir, 'hcc1395_harmony_comparison.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    print(f"   ✅ 对比图已保存到: {plot_path}")

def main():
    parser = argparse.ArgumentParser(description="HCC1395批次校正对比分析")
    parser.add_argument("--data_dir", type=str, default="data/hcc1395_multicenter", help="数据下载目录")
    parser.add_argument("--output_dir", type=str, default="output/hcc1395_harmony", help="输出目录")
    parser.add_argument("--existing_data_path", type=str, required=True, help="已存在的h5ad文件路径")
    args = parser.parse_args()
    
    print("🧬" + "="*60)
    print("🧬 HCC1395批次校正对比分析")
    print("🧬" + "="*60)
    
    # 1. 加载和预处理数据
    adata_original = load_data(args.existing_data_path)
    if adata_original is None: return
    adata_original = preprocess(adata_original)
    if adata_original is None: return
    
    # 从原始数据中提取推荐的批次键
    pca_data = adata_original.obsm['X_pca']
    batch_keys = ['batch', 'platform', 'center']
    best_score, best_key = 0, 'batch'
    for key in batch_keys:
        if key in adata_original.obs.columns and adata_original.obs[key].nunique() > 1:
            try:
                score = silhouette_score(pca_data, adata_original.obs[key])
                if score > best_score:
                    best_score, best_key = score, key
            except:
                pass
    
    print(f"\n📊 推荐批次键 (PCA): '{best_key}' (轮廓系数: {best_score:.4f})")
    
    # 2. 运行Harmony
    adata_harmony = run_harmony_integration(adata_original, best_key)

    # 3. 创建对比可视化图
    create_comparison_plots(adata_original, adata_harmony, best_key, 'celltype', args.output_dir)

    print(f"\n🎉 分析完成!")
    print(f"📁 所有结果保存在: {args.output_dir}")

if __name__ == "__main__":
    main()