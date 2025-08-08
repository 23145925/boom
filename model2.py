# /model2.py
# 描述: 使用 PyTorch Lightning 定义 DMTEVT 模型架构 (已修复)。

import lightning as pl
import torch
from torch import nn

class NN_FCBNRL_MM(nn.Module):
    def __init__(self, i, o, r=True, b=True, d=True):
        super().__init__()
        m = [nn.Linear(i, o)]
        if d: m.append(nn.Dropout(p=0.02))
        if b: m.append(nn.BatchNorm1d(o))
        if r: m.append(nn.LeakyReLU(0.1))
        self.block = nn.Sequential(*m)
    def forward(self, x): return self.block(x)

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, hidden_size, num_input_dim, num_use_moe, **kwargs):
        super().__init__()
        self.use_moe = num_use_moe > 1
        def create_net():
            layers = [NN_FCBNRL_MM(num_input_dim, hidden_size)]
            for _ in range(num_layers): layers.append(NN_FCBNRL_MM(hidden_size, hidden_size))
            layers.append(NN_FCBNRL_MM(hidden_size, hidden_size, r=False))
            return nn.Sequential(*layers)
        self.enc = nn.ModuleList([create_net() for _ in range(num_use_moe)]) if self.use_moe else create_net()
        self.fc = nn.Sequential(NN_FCBNRL_MM(hidden_size, num_input_dim, r=False))
    def forward(self, x):
        if self.use_moe: return torch.stack([self.fc(enc(x)) for enc in self.enc], dim=1)
        else: return self.fc(self.enc(x))

class DMTEVT_model(pl.LightningModule):
    # --- START: 已修复 TypeError 的 __init__ 方法 ---
    def __init__(self, num_input_dim: int, T_hidden_size: int, T_num_layers: int,
                 num_use_moe: int, exaggeration_lat: float, exaggeration_emb: float,
                 nu_lat: float, nu_emb: float, lr: float, **kwargs):
        super().__init__()
        self.save_hyperparameters()

        self.enc = TransformerEncoder(
            num_layers=self.hparams.T_num_layers,
            hidden_size=self.hparams.T_hidden_size,
            num_input_dim=self.hparams.num_input_dim,
            num_use_moe=self.hparams.num_use_moe
        )
        
        vis_input_dim = self.hparams.num_input_dim * self.hparams.num_use_moe
        self.vis = nn.Sequential(
            NN_FCBNRL_MM(vis_input_dim, 500),
            NN_FCBNRL_MM(500, 2, r=False, b=False)
        )
    # --- END: 已修复的部分 ---

    def forward(self, x):
        lat_high = self.enc(x)
        lat_vis = self.vis(lat_high.view(x.size(0), -1))
        return lat_high, lat_vis
    def t_sim(self, dist_mat, df):
        num = (1.0 + dist_mat**2 / df).pow(-(df + 1.0) / 2.0)
        return num / (torch.sum(num, dim=1, keepdim=True) - torch.diag(num).unsqueeze(1) + 1e-6)
    def contrastive_loss(self, feat, exag, nu):
        bs = feat.shape[0] // 2
        feat_norm = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)
        za, zb = feat_norm[:bs], feat_norm[bs:]
        sim_ab, sim_aa = self.t_sim(torch.cdist(za, zb), nu), self.t_sim(torch.cdist(za, za), nu)
        align = torch.diagonal(sim_ab).log().mean()
        self_mask = torch.eye(bs, device=feat.device, dtype=torch.bool)
        sim_aa.masked_fill_(self_mask, 0.0)
        uniform = (torch.cat((sim_ab.T, sim_aa), 1).logsumexp(1).mean() + torch.cat((sim_aa, sim_ab), 1).logsumexp(1).mean()) / 2.0
        return -(exag * align - uniform)
    def training_step(self, batch, batch_idx):
        data_input = torch.cat([batch["data_input_item"], batch["data_input_aug"]], dim=0)
        lat_high, lat_vis = self(data_input)
        lat_mean = lat_high.mean(1) if self.hparams.num_use_moe > 1 else lat_high
        loss_lat = self.contrastive_loss(lat_mean, self.hparams.exaggeration_lat, self.hparams.nu_lat)
        loss_emb = self.contrastive_loss(lat_vis, self.hparams.exaggeration_emb, self.hparams.nu_emb)
        loss = (loss_lat + loss_emb) / 2.0
        self.log_dict({"train_loss": loss, "loss_lat": loss_lat, "loss_emb": loss_emb}, prog_bar=True, on_step=True, on_epoch=False, logger=True)
        return loss
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        _, lat_vis = self(batch["data_input_item"])
        return {"coords": lat_vis, "indices": batch["index"]}