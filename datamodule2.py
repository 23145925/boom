# /datamodule2.py
# 描述: 最终版数据模块，用于scRNA-seq数据加载和预处理。

import os
import lightning as pl
from torch.utils.data import DataLoader, Dataset
import torch
import numpy as np
import scanpy as sc
import joblib
from pynndescent import NNDescent

class CustomDataset(Dataset):
    def __init__(self, data, label, batch_id, neighbors_index):
        self.data, self.label, self.batch_id, self.neighbors_index = data, label, batch_id, neighbors_index
    def __len__(self):
        return len(self.data)
    def augment(self, item, index):
        n_idx = np.random.choice(self.neighbors_index[index])
        alpha = np.random.uniform(0.2, 0.8)
        return item, item * alpha + self.data[n_idx] * (1 - alpha)
    def __getitem__(self, index):
        item, label, b_id = self.data[index], self.label[index], self.batch_id[index]
        d1, d2 = self.augment(item, index)
        return {"data_input_item": torch.from_numpy(d1.astype(np.float32)), "data_input_aug": torch.from_numpy(d2.astype(np.float32)), "label": label, "batch_id": b_id, "index": index}

class SingleModalityDataModule(pl.LightningDataModule):
    def __init__(self, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.adata = None
    def _process_adata_from_raw(self):
        print(f"从文件加载数据: {self.hparams.raw_data_file_path}")
        adata = sc.read_h5ad(self.hparams.raw_data_file_path)
        print(f"初始数据: {adata.n_obs} 个细胞, {adata.n_vars} 个基因")
        adata.var['mt'] = adata.var_names.str.startswith(('MT-', 'mt-'))
        sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
        sc.pp.filter_cells(adata, min_genes=self.hparams.min_genes)
        sc.pp.filter_genes(adata, min_cells=self.hparams.min_cells_for_genes)
        adata = adata[adata.obs.n_genes_by_counts > self.hparams.min_counts, :]
        adata = adata[adata.obs.n_genes_by_counts < self.hparams.max_counts, :]
        if 'pct_counts_mt' in adata.obs:
            adata = adata[adata.obs.pct_counts_mt < self.hparams.mt_percent_threshold, :]
        print(f"过滤后: {adata.n_obs} 个细胞, {adata.n_vars} 个基因")
        sc.pp.normalize_total(adata, target_sum=self.hparams.normalization_target)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=self.hparams.hvg_n_top_genes, flavor='seurat_v3')
        adata.raw = adata
        adata = adata[:, adata.var.highly_variable].copy()
        if self.hparams.skip_scaling: print("⚠️ 在 PCA 前跳过数据缩放，以保留批次结构。")
        else: sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, n_comps=self.hparams.pca_dim, svd_solver='arpack')
        return adata
    def setup(self, stage: str = None):
        print("\n🚀 开始初始化数据模块...")
        fname = os.path.basename(self.hparams.raw_data_file_path).split('.')[0]
        cache_path = os.path.join("output/processed_data", f"processed_{fname}_pca{self.hparams.pca_dim}.h5ad")
        if self.hparams.use_cache and os.path.exists(cache_path):
            print(f"📦 从缓存加载已处理的数据: {cache_path}")
            self.adata = sc.read_h5ad(cache_path)
        else:
            print("🔄 未找到缓存。从头开始处理数据...")
            self.adata = self._process_adata_from_raw()
            if self.hparams.use_cache:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                self.adata.write_h5ad(cache_path, compression="gzip")
        pca_dim = min(self.hparams.pca_dim, self.adata.obsm['X_pca'].shape[1])
        self.data = np.asarray(self.adata.obsm['X_pca'][:, :pca_dim])
        self.adata.obs[self.hparams.label_key] = self.adata.obs[self.hparams.label_key].astype('category')
        self.adata.obs[self.hparams.batch_key] = self.adata.obs[self.hparams.batch_key].astype('category')
        self.label = self.adata.obs[self.hparams.label_key].cat.codes.to_numpy(dtype=np.int32)
        self.batch_id = self.adata.obs[self.hparams.batch_key].cat.codes.to_numpy(dtype=np.int32)
        self.neighbors_index = self._cal_near_index()
        self.dataset = CustomDataset(self.data, self.label, self.batch_id, self.neighbors_index)
        print("✅ 数据模块设置完成!")
    def _cal_near_index(self):
        fname = os.path.basename(self.hparams.raw_data_file_path).split('.')[0]
        filename = f"save_near_index/near_idx_pca{self.hparams.pca_dim}_K{self.hparams.K}_{fname}.pkl"
        os.makedirs("save_near_index", exist_ok=True)
        if os.path.exists(filename):
            print(f"📦 从缓存加载近邻索引: {filename}")
            return joblib.load(filename)
        else:
            print(f"🔍 正在计算最近邻 (K={self.hparams.K})...")
            index = NNDescent(self.data, n_jobs=-1, metric='euclidean', random_state=42)
            n_idx, _ = index.query(self.data, k=self.hparams.K + 1)
            joblib.dump(n_idx[:, 1:], filename)
            return n_idx[:, 1:]
    def train_dataloader(self):
        return DataLoader(self.dataset, batch_size=self.hparams.batch_size, num_workers=self.hparams.num_workers, shuffle=True, drop_last=True, pin_memory=True)
    def predict_dataloader(self):
        class PredDS(Dataset):
            def __init__(self, data): self.data = data
            def __len__(self): return len(self.data)
            def __getitem__(self, i): return {"data_input_item": torch.from_numpy(self.data[i].astype(np.float32)), "index": i}
        return DataLoader(PredDS(self.data), batch_size=self.hparams.batch_size * 2, num_workers=self.hparams.num_workers, shuffle=False, pin_memory=True)