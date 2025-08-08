# check_h5ad_metadata.py
import os
import scanpy as sc
import pandas as pd
import argparse
import warnings

# 忽略scanpy的FutureWarning
warnings.filterwarnings('ignore', category=FutureWarning)

def check_h5ad(data_path: str):
    """加载h5ad文件并打印其元数据信息"""
    
    print(f"🧬" + "="*50)
    print(f"🧬 检查文件: {data_path}")
    print(f"🧬" + "="*50)

    try:
        # 加载数据
        adata = sc.read_h5ad(data_path)
        print(f"\n✅ 数据加载成功")
        print(f"   - 形状 (cells, genes): {adata.shape}")
        
        # 打印元数据
        print(f"\n📊 细胞元数据 (adata.obs):")
        if adata.obs.empty:
            print("   - adata.obs 为空。")
            return

        print(f"   - 列名: {list(adata.obs.columns)}")
        print("\n--- 详细信息 ---")
        
        for col in adata.obs.columns:
            if adata.obs[col].nunique() > 50:
                print(f"   - 列 '{col}': 包含 {adata.obs[col].nunique()} 个唯一值 (可能为连续值)")
            else:
                unique_values = adata.obs[col].unique().tolist()
                print(f"   - 列 '{col}': 包含 {len(unique_values)} 个唯一值")
                print(f"     -> 示例值: {unique_values[:10]}") # 只显示前10个
    
    except FileNotFoundError:
        print(f"\n❌ 错误: 未找到文件 '{data_path}'。")
        print("请检查文件路径是否正确。")
    except Exception as e:
        print(f"\n❌ 错误: 加载文件时发生异常: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="检查h5ad文件的元数据。")
    parser.add_argument("data_path", type=str, 
                        help="需要检查的.h5ad文件的完整路径。")
    args = parser.parse_args()
    
    check_h5ad(args.data_path)