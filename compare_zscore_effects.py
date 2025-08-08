# datamodule1.py
# --- 专门用于Immune_ALL_human.h5ad数据集的预处理模块 ---

import os
import lightning as pl
from torch.utils.data import DataLoader, Dataset
import torch
import numpy as np
import scanpy as sc
import joblib
from pynndescent import NNDescent
import pandas as pd

class CustomDataset(Dataset):
    def __init__(self, data, label, batch_id, neighbors_index):
        self.data = data
        self.label = label
        self.batch_id = batch_id
        self.neighbors_index = neighbors_index
    def __len__(self):
        return len(self.data)
    def augment(self, data_input_item, index, uniform_param=1.0):
        neighbor_index_list = self.neighbors_index[index]
        selected_index = np.random.choice(neighbor_index_list)
        alpha = np.random.uniform(0, uniform_param)
        selected_data_input = self.data[selected_index]
        data_input_aug = data_input_item * alpha + selected_data_input * (1 - alpha)
        return data_input_item, data_input_aug
    def __getitem__(self, index):
        data_input_item = self.data[index]
        label = self.label[index]
        batch_id = self.batch_id[index]
        data_input_item, data_input_aug = self.augment(data_input_item, index)
        return {"data_input_item": torch.from_numpy(data_input_item.astype(np.float32)), "data_input_aug": torch.from_numpy(data_input_aug.astype(np.float32)), "label": label, "batch_id": batch_id, "index": index}

class SingleModalityDataModule(pl.LightningDataModule):
    def __init__(self, raw_data_file_path: str = "/root/yxc/Harmony_HDTree/dmtme4cellmerge/try2/data/hcc1395_multicenter/Immune_ALL_human.h5ad", batch_key: str = "batch", label_key: str = "celltype", min_genes: int = 500, min_counts: int = 1000, max_counts: int = 20000, mt_percent_threshold: float = 10.0, min_cells_for_genes: int = 3, hvg_min_mean: float = 0.0125, hvg_max_mean: float = 3.0, hvg_min_disp: float = 0.5, pca_dim: int = 50, batch_size: int = 512, K: int = 10, sample_data_size: int = 0, use_cache: bool = True, num_workers: int = 4, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.adata = None

    def _process_adata_from_raw(self):
        print(f"从h5ad文件加载数据: {self.hparams.raw_data_file_path}")
        adata = sc.read_h5ad(self.hparams.raw_data_file_path)
        if self.hparams.sample_data_size > 0 and self.hparams.sample_data_size < adata.shape[0]:
            indices = np.random.choice(adata.shape[0], self.hparams.sample_data_size, replace=False)
            adata = adata[indices, :].copy()
        print(f"数据规模: {adata.n_obs} cells, {adata.n_vars} genes")
        if adata.X.max() > 100:
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
        
        adata.raw = adata
        
        if 'highly_variable' not in adata.var.columns or not adata.var.highly_variable.any():
            sc.pp.highly_variable_genes(adata, min_mean=self.hparams.hvg_min_mean, max_mean=self.hparams.hvg_max_mean, min_disp=self.hparams.hvg_min_disp)
            adata = adata[:, adata.var.highly_variable].copy()
        
        # === 关键修改：移除Z-score标准化 ===
        if 'X_pca' not in adata.obsm:
            print("⚠️ 已移除Z-score标准化，以保留批次效应。")
            # sc.pp.scale(adata, max_value=10) # 这行被注释掉了
            sc.tl.pca(adata, n_comps=self.hparams.pca_dim, svd_solver='arpack')
        return adata
    
    def setup(self, stage: str = None, processed_data_path: str = None):
        print("🚀 DataModule setup starting...")
        if processed_data_path and os.path.exists(processed_data_path):
            print(f"📂 从指定路径加载数据: {processed_data_path}")
            self.adata = sc.read_h5ad(processed_data_path)
        else:
            cache_path = f"output/processed_data/hcc1395_processed_pca{self.hparams.pca_dim}.h5ad"
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if self.hparams.use_cache and os.path.exists(cache_path):
                print(f"💾 从缓存加载数据: {cache_path}")
                self.adata = sc.read_h5ad(cache_path)
            else:
                self.adata = self._process_adata_from_raw()
                if self.hparams.use_cache:
                    print(f"💾 缓存数据到: {cache_path}")
                    self.adata.write_h5ad(cache_path)

        if 'X_pca' not in self.adata.obsm:
            print("⚠️ 'X_pca' 不存在，正在计算PCA...")
            sc.pp.pca(self.adata, n_comps=self.hparams.pca_dim)
        
        pca_dim = min(self.hparams.pca_dim, self.adata.obsm['X_pca'].shape[1])
        self.data = np.asarray(self.adata.obsm['X_pca'][:, :pca_dim])
        self.adata.obs[self.hparams.label_key] = self.adata.obs[self.hparams.label_key].astype('category')
        self.adata.obs[self.hparams.batch_key] = self.adata.obs[self.hparams.batch_key].astype('category')
        cell_types_series = self.adata.obs[self.hparams.label_key]
        batches_series = self.adata.obs[self.hparams.batch_key]
        self.label = cell_types_series.cat.codes.to_numpy(dtype=np.int32)
        self.batch_id = batches_series.cat.codes.to_numpy(dtype=np.int32)
        print(f"数据准备完成: {len(self.data)} cells, {len(cell_types_series.cat.categories)} cell types, {len(batches_series.cat.categories)} batches")
        self.neighbors_index = self._cal_near_index()
        self.dataset = CustomDataset(self.data, self.label, self.batch_id, self.neighbors_index)
        print("✅ DataModule setup complete")

    def _cal_near_index(self):
        filename = f"save_near_index/near_index_pca{self.hparams.pca_dim}_size_{self.data.shape[0]}_K{self.hparams.K}.pkl"
        os.makedirs("save_near_index", exist_ok=True)
        if not os.path.exists(filename):
            print(f"⚙️  计算并保存近邻索引: {filename}")
            index = NNDescent(self.data, n_jobs=-1)
            neighbors_index, _ = index.query(self.data, k=self.hparams.K + 1)
            joblib.dump(neighbors_index[:, 1:], filename)
            return neighbors_index[:, 1:]
        print(f"💾 从缓存加载近邻索引: {filename}")
        return joblib.load(filename)

    def save_processed_sampled_data(self, output_path: str):
        if self.adata is not None:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            self.adata.write_h5ad(output_path, compression="gzip")

    def train_dataloader(self):
        return DataLoader(self.dataset, batch_size=self.hparams.batch_size, num_workers=self.hparams.num_workers, shuffle=True, drop_last=True, pin_memory=True)

    def predict_dataloader(self):
        class _PredictDataset(Dataset):
            def __init__(self, data):
                self.data = data
            def __len__(self):
                return len(self.data)
            def __getitem__(self, index):
                return {"data_input_item": torch.from_numpy(self.data[index].astype(np.float32)), "index": index}
        return DataLoader(_PredictDataset(self.data), batch_size=self.hparams.batch_size * 2, num_workers=self.hparams.num_workers, shuffle=False, drop_last=False, pin_memory=True)