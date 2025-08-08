# /analysis2.py
# 描述: 训练后用于比较批次校正方法效果的分析脚本 。

import os
import sys
import yaml
import torch
import lightning as pl
import scanpy as sc
import numpy as np
import pandas as pd
import argparse
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings('ignore')

# 配置 Scanpy
sc.settings.verbosity = 2
# sc.settings.set_figure_params(dpi=100, facecolor='white', frameon=False) # 已注释掉以避免递归错误

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from model2 import DMTEVT_model
from datamodule2 import SingleModalityDataModule

def calculate_metrics(adata, batch_key, label_key, embedding_key):
    embedding = adata.obsm[embedding_key]
    batch_labels = adata.obs[batch_key].values
    cell_type_labels = adata.obs[label_key].values
    batch_sil = silhouette_score(embedding, batch_labels)
    celltype_sil = silhouette_score(embedding, cell_type_labels)
    return {'批次轮廓系数 (↓)': batch_sil, '细胞类型轮廓系数 (↑)': celltype_sil}

def run_analysis(args):
    print("="*60 + "\n🧬 单细胞批次校正分析流程\n" + "="*60)
    with open(args.config_path, 'r') as f: config = yaml.safe_load(f)
    
    batch_key = config['data']['init_args']['batch_key']
    label_key = config['data']['init_args']['label_key']

    datamodule = SingleModalityDataModule(**config['data']['init_args'])
    datamodule.setup(stage='predict')
    adata = datamodule.adata.copy()
    print(f"✅ 数据加载完成: {adata.n_obs} 个细胞, {adata.n_vars} 个基因")

    if args.ckpt_path and os.path.exists(args.ckpt_path):
        print(f"\n🤖 正在加载并运行 DMT 模型: {args.ckpt_path}")
        model = DMTEVT_model.load_from_checkpoint(args.ckpt_path)
        trainer = pl.Trainer(accelerator="gpu", devices=1, logger=False, enable_progress_bar=True)
        preds = trainer.predict(model, datamodule=datamodule)
        coords = torch.cat([p['coords'] for p in preds]).cpu().numpy()
        indices = torch.cat([p['indices'] for p in preds]).cpu().numpy()
        adata.obsm['X_dmt'] = np.zeros_like(coords)
        adata.obsm['X_dmt'][indices] = coords
        print("   ✅ DMT 模型嵌入已生成")
    else:
        print("\n🤖 未找到或未提供模型检查点。跳过 DMT 模型分析。")

    print("\n🎵 运行 Harmony 进行批次校正...")
    try:
        sc.external.pp.harmony_integrate(adata, key=batch_key, basis='X_pca', adjusted_basis='X_harmony', max_iter_harmony=20)
        print("   ✅ Harmony 完成。")
    except Exception as e: print(f"   ❌ Harmony 运行失败: {e}")

    print("\n🗺️ 计算 UMAP 嵌入...")
    reps = {'pca': '原始 PCA', 'harmony': 'Harmony', 'dmt': 'DMT 模型'}
    for key, name in reps.items():
        if f'X_{key}' in adata.obsm:
            sc.pp.neighbors(adata, use_rep=f'X_{key}', n_neighbors=15, random_state=42)
            sc.tl.umap(adata, random_state=42)
            adata.obsm[f'X_umap_{key}'] = adata.obsm['X_umap']
            print(f"   ✅ {name} 的 UMAP 计算完成。")

    print("\n📊 计算性能指标...")
    results = [calculate_metrics(adata, batch_key, label_key, f'X_umap_{k}') | {'方法': v} for k, v in reps.items() if f'X_umap_{k}' in adata.obsm]
    metrics_df = pd.DataFrame(results).set_index('方法')
    print("\n--- 指标摘要 ---\n", metrics_df.round(4))

    print("\n🎨 生成比较图...")
    output_plot_dir = os.path.join(args.output_dir, "analysis_plots")
    os.makedirs(output_plot_dir, exist_ok=True)
    
    valid_methods = [k for k in reps if f'X_umap_{k}' in adata.obsm]
    if valid_methods:
        fig, axes = plt.subplots(len(valid_methods), 2, figsize=(12, 5 * len(valid_methods)))
        axes = axes.reshape(-1, 2)
        for i, key in enumerate(valid_methods):
            sc.pl.embedding(adata, basis=f'X_umap_{key}', color=batch_key, title=f'{reps[key]}\n(按批次)', ax=axes[i, 0], show=False)
            sc.pl.embedding(adata, basis=f'X_umap_{key}', color=label_key, title=f'{reps[key]}\n(按细胞类型)', ax=axes[i, 1], show=False, legend_loc='on data', legend_fontsize=6)
        plt.tight_layout()
        plt.savefig(os.path.join(output_plot_dir, 'UMAP_comparison.png'), dpi=300)
        plt.close()
        print(f"   ✅ UMAP 比较图已保存。")

    print("\n💾 保存最终结果...")
    metrics_df.to_csv(os.path.join(args.output_dir, "comparison_metrics.csv"))
    adata.write_h5ad(os.path.join(args.output_dir, "final_analysis_result.h5ad"), compression="gzip")
    print(f"   ✅ 所有结果已保存至: {args.output_dir}")
    print("\n🎉 分析已成功完成!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单细胞分析与比较流程")
    parser.add_argument("--ckpt_path", type=str, default="", help="训练好的 DMT 模型检查点路径。")
    parser.add_argument("--config_path", type=str, default="config2.yml", help="YAML 配置文件路径。")
    parser.add_argument("--output_dir", type=str, default="output/final_analysis", help="保存分析结果的目录。")
    args = parser.parse_args()
    run_analysis(args)