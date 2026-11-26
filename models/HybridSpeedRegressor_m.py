# -*- coding: utf-8 -*-
"""
Created on Sat May 30 14:47:48 2026

@author: tjx00
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import argparse
import random

# ==================== 配置 ====================
DEFAULT_FEATURE_DIR = "/hpc2hdd/home/jtang022/mtjdata/mtj_features"
DEFAULT_LABEL_CSV   = "/hpc2hdd/home/jtang022/mtjdata/labels/labels.csv"
DEFAULT_OUTPUT_DIR  = "/hpc2hdd/home/jtang022/mtjdata/checkpoints"
BATCH_SIZE          = 64
EPOCHS              = 200
LEARNING_RATE       = 1e-3
WEIGHT_DECAY        = 1e-4
VAL_SPLIT           = 0.2
SEED                = 42
WARMUP_EPOCHS       = 5
EARLY_STOP_PATIENCE = 50
NUM_WORKERS         = 2
V_MAX               = 35.0
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"
# ==============================================


# ------------------------- 非对称卷积残差块 -------------------------
class AsymResBlock(nn.Module):
    """1×3(水平) + 3×1(垂直) 分解卷积 + 残差 + SE"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        hidden = out_ch // 2

        self.conv_h = nn.Sequential(
            nn.Conv2d(in_ch, hidden, (1, 3), stride=stride, padding=(0, 1), bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True)
        )
        self.conv_v = nn.Sequential(
            nn.Conv2d(in_ch, hidden, (3, 1), stride=stride, padding=(1, 0), bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        )

        se_hidden = max(out_ch // 8, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, se_hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(se_hidden, out_ch, 1),
            nn.Sigmoid()
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        h = self.conv_h(x)
        v = self.conv_v(x)
        out = self.fuse(torch.cat([h, v], dim=1))
        out = out * self.se(out)
        return self.act(out + residual)


# ------------------------- 物理统计量 -------------------------
class PhysicalStats(nn.Module):
    """从 MTJ 概率图提取无参数统计量"""
    def forward(self, x):
        prob = x[:, 0:1, :, :]
        p_mean = prob.mean(dim=[2, 3])
        p_var  = prob.var(dim=[2, 3])
        active = (prob > 0.5).float().mean(dim=[2, 3])
        return torch.cat([p_mean, p_var, active], dim=1)  # (B, 3)


# ------------------------- 混合主干 -------------------------
class HybridSpeedRegressor(nn.Module):
    """
    输入: [MTJ, ∇x, ∇y, dist] 4×128×128
    通道: 32→56→88→128→192, blocks: [1, 2, 3, 1]
    ~500K 参数
    """
    def __init__(self, in_channels=4, dropout=0.25,
                 ch_list=[32, 56, 88, 128, 192],
                 blocks_per_stage=[1, 2, 3, 1]):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, ch_list[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(ch_list[0]),
            nn.ReLU(inplace=True)
        )

        self.stages = nn.ModuleList()
        prev = ch_list[0]
        for i, ch in enumerate(ch_list[1:]):
            stage_blocks = []
            for j in range(blocks_per_stage[i]):
                stride = 2 if (j == 0 and i < len(ch_list) - 2) else 1
                stage_blocks.append(AsymResBlock(prev, ch, stride=stride))
                prev = ch
            self.stages.append(nn.Sequential(*stage_blocks))

        fusion_dim = 80
        self.stage_channels = [ch_list[0]] + ch_list[1:]       # [32, 56, 88, 128, 192]
        self.fusion_indices = [1, 2, 3, 4]
        self.align_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.stage_channels[i], fusion_dim, 1, bias=False),
                nn.BatchNorm2d(fusion_dim)
            ) for i in self.fusion_indices
        ])

        self.phys_stats = PhysicalStats()

        head_in = fusion_dim * len(self.fusion_indices) + 3     # 80*4 + 3 = 323
        self.shared = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, fusion_dim * 2),                 # 323→160
            nn.ReLU(inplace=True),
        )
        self.v_head = nn.Sequential(
            nn.Dropout(dropout * 0.6),
            nn.Linear(fusion_dim * 2, fusion_dim),              # 160→80
            nn.ReLU(inplace=True),
            nn.Linear(fusion_dim, 2)                            # 80→2
        )
        self.mag_head = nn.Sequential(
            nn.Linear(fusion_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        phys = self.phys_stats(x)

        fusion_feats = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            fusion_feats.append(x)

        aligned = []
        for i, f in enumerate(fusion_feats):
            a = self.align_convs[i](f)
            a = nn.functional.adaptive_avg_pool2d(a, 1)
            aligned.append(a)

        fused = torch.cat([a.flatten(1) for a in aligned], dim=1)
        combined = torch.cat([fused, phys], dim=1)
        shared = self.shared(combined)
        return self.v_head(shared), self.mag_head(shared)


# ------------------------- 数据集（4 通道）-------------------------
class SpeedDataset(Dataset):
    def __init__(self, feature_dir, label_csv,
                 v_max=35.0, split='train', val_split=0.2, seed=42):
        self.feature_dir = feature_dir
        self.v_max = v_max

        df = pd.read_csv(label_csv)
        df = df.sort_values('image_index').reset_index(drop=True)
        df['image_index'] = df['image_index'].astype(int)

        rng = np.random.RandomState(seed)
        indices = rng.permutation(len(df))
        val_size = int(len(df) * val_split)
        self.indices = indices[val_size:] if split == 'train' else indices[:val_size]
        self.df = df.iloc[self.indices].reset_index(drop=True)

        valid = []
        for idx in self.df['image_index'].values:
            fname = f"{int(idx)}_mtj.npy"
            valid.append(os.path.exists(os.path.join(feature_dir, fname)))
        self.df = self.df[valid].reset_index(drop=True)
        print(f"[{split}] {len(self.df)} samples")

        if len(self.df) > 0:
            self.dist_mean = float(self.df['cam_dist'].mean())
            self.dist_std  = float(self.df['cam_dist'].std()) + 1e-8
        else:
            self.dist_mean, self.dist_std = 0.0, 1.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = int(row['image_index'])
        feat = np.load(os.path.join(self.feature_dir, f"{image_id}_mtj.npy")).astype(np.float32)

        mtj = feat[np.newaxis, ...]
        gy = np.gradient(feat, axis=0).astype(np.float32)[np.newaxis, ...]
        gx = np.gradient(feat, axis=1).astype(np.float32)[np.newaxis, ...]
        d = (row['cam_dist'] - self.dist_mean) / self.dist_std
        dist_ch = np.full((1, 128, 128), d, dtype=np.float32)

        feat_4ch = np.concatenate([mtj, gx, gy, dist_ch], axis=0)

        feat_t = torch.from_numpy(feat_4ch)
        v_r = row['v_r'] / self.v_max
        v_t = row['v_t'] / self.v_max
        return feat_t, torch.tensor([v_r, v_t], dtype=torch.float32), \
               torch.tensor([np.sqrt(v_r**2 + v_t**2)], dtype=torch.float32)


# ------------------------- 数据增强（仅高斯噪声，无 MixUp）-------------------------
def augment(feat, noise_std=0.015):
    if noise_std > 1e-6 and random.random() < 0.5:
        ch0 = feat[:, 0:1] + torch.randn_like(feat[:, 0:1]) * noise_std
        feat = torch.cat([ch0, feat[:, 1:]], dim=1)
    return feat


# ------------------------- 复合损失 -------------------------
class CompositeLoss(nn.Module):
    def __init__(self, v_r_weight=2.0, mag_weight=0.3):
        super().__init__()
        self.v_r_weight = v_r_weight
        self.mag_weight = mag_weight
        self.l1 = nn.SmoothL1Loss(reduction='none')

    def forward(self, v_pred, m_pred, v_true, m_true):
        loss_v = self.l1(v_pred, v_true)
        loss_v[:, 0] *= self.v_r_weight
        loss_v = loss_v.mean()
        loss_m = nn.functional.smooth_l1_loss(m_pred, m_true)
        return loss_v + self.mag_weight * loss_m


# ------------------------- 训练 / 验证 -------------------------
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0.0, 0
    for feats, targets, mag_true in loader:
        feats, targets, mag_true = feats.to(device), targets.to(device), mag_true.to(device)
        feats = augment(feats)

        optimizer.zero_grad()
        v_pred, m_pred = model(feats)
        loss = criterion(v_pred, m_pred, targets, mag_true)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * feats.size(0)
        n += feats.size(0)
    return total_loss / n


def validate(model, loader, criterion, device, v_max=35.0):
    model.eval()
    total_loss, mae_r, mae_t, n = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for feats, targets, mag_true in loader:
            feats, targets, mag_true = feats.to(device), targets.to(device), mag_true.to(device)
            v_pred, m_pred = model(feats)
            loss = criterion(v_pred, m_pred, targets, mag_true)
            total_loss += loss.item() * feats.size(0)

            preds = v_pred * v_max
            trues = targets * v_max
            mae_r += torch.abs(preds[:, 0] - trues[:, 0]).sum().item()
            mae_t += torch.abs(preds[:, 1] - trues[:, 1]).sum().item()
            n += feats.size(0)
    return total_loss / n, mae_r / n, mae_t / n


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------- 主函数 -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature_dir', type=str, default=DEFAULT_FEATURE_DIR)
    parser.add_argument('--label_csv', type=str, default=DEFAULT_LABEL_CSV)
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY)
    parser.add_argument('--val_split', type=float, default=VAL_SPLIT)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--warmup', type=int, default=WARMUP_EPOCHS)
    parser.add_argument('--patience', type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument('--num_workers', type=int, default=NUM_WORKERS)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--v_max', type=float, default=V_MAX)
    parser.add_argument('--v_r_weight', type=float, default=2.0)
    parser.add_argument('--mag_weight', type=float, default=0.3)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {args.device} | lr: {args.lr} | wd: {args.weight_decay} | "
          f"v_r_weight: {args.v_r_weight}")

    train_dataset = SpeedDataset(args.feature_dir, args.label_csv, args.v_max,
                                 'train', args.val_split, args.seed)
    val_dataset   = SpeedDataset(args.feature_dir, args.label_csv, args.v_max,
                                 'val',   args.val_split, args.seed)

    train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = HybridSpeedRegressor(in_channels=4).to(args.device)
    n = count_parameters(model)
    print(f"Params: {n:,}")

    criterion = CompositeLoss(args.v_r_weight, args.mag_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        if epoch < args.warmup:
            return (epoch + 1) / args.warmup
        progress = (epoch - args.warmup) / max(args.epochs - args.warmup, 1)
        return max(0.5 * (1 + np.cos(np.pi * progress)), 1e-3)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float('inf')
    best_mae = (0.0, 0.0)
    patience, best_epoch = 0, 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, args.device)
        val_loss, mae_r, mae_t = validate(model, val_loader, criterion, args.device, args.v_max)
        lr_now = scheduler.get_last_lr()[0]
        scheduler.step()

        print(f"Epoch {epoch:3d}/{args.epochs} | LR: {lr_now:.2e} | "
              f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
              f"MAE_r: {mae_r:.3f} | MAE_t: {mae_t:.3f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_mae = (mae_r, mae_t)
            best_epoch = epoch
            patience = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pth'))
            print("  -> best")
        else:
            patience += 1
            if patience >= args.patience:
                print(f"Early stop at epoch {epoch}")
                break

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'last_model.pth'))
    print(f"\nDone. Best: epoch {best_epoch}, MAE_r: {best_mae[0]:.3f}, MAE_t: {best_mae[1]:.3f}")


if __name__ == "__main__":
    main()