# /train2.py
# 描述: 训练批次校正模型的主脚本 (已修复)。

import os
import sys
import yaml
import lightning as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import EarlyStopping

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from datamodule2 import SingleModalityDataModule
from model2 import DMTEVT_model

def main():
    config_path = 'config2.yml'
    print(f"--- 从文件加载配置: {config_path} ---")

    if not os.path.exists(config_path):
        print(f"❌ 配置文件未找到: {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    pl.seed_everything(config.get('seed_everything', 42))

    datamodule = SingleModalityDataModule(**config['data']['init_args'])
    model = DMTEVT_model(**config['model']['init_args'])

    trainer_args = config['trainer'].copy()
    logger = TensorBoardLogger(**trainer_args.pop('logger')['init_args'])
    
    checkpoint_dir = 'output/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    callbacks = [EarlyStopping(monitor='train_loss', patience=10, mode='min', verbose=True)]

    trainer = pl.Trainer(**trainer_args, logger=logger, callbacks=callbacks)

    print("--- 设置数据模块 ---")
    datamodule.setup(stage='fit')
    
    print("\n--- 开始模型训练 ---")
    trainer.fit(model, datamodule=datamodule)

    print("\n--- 训练结束 ---")
    
    # --- 已修复: 手动保存最终模型以确保文件存在 ---
    final_model_path = os.path.join(checkpoint_dir, "final_model.ckpt")
    trainer.save_checkpoint(final_model_path)
    print(f"✅ 最终模型已手动保存至: {final_model_path}")
    
    print("\n=== 下一步: 分析 ===")
    print("现在您可以使用上面保存的最终模型路径来运行分析脚本:")
    print(f'python analysis2.py --ckpt_path "{final_model_path}" --config_path "{config_path}"')

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()