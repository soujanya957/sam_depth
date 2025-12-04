#!/usr/bin/env python3
"""
train_fair.py

Train SAM + Depth Fusion with prompt-aware losses and robust regularization.
"""

import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

import sys
sys.path.append('scripts')
from nyu_dataset import get_dataloaders  # expect train/val dataloaders returning dicts
from sam_depth_fusion import SAMDepthFusion

# -------------------------
# Loss & metrics
# -------------------------
bce_with_logits = nn.BCEWithLogitsLoss(reduction='none')


def binary_iou(pred_mask, gt_mask):
    # pred_mask, gt_mask are binary uint8 or bool tensors (B,H,W)
    pred = pred_mask.bool()
    gt = gt_mask.bool()
    inter = (pred & gt).float().sum(dim=(1, 2))
    union = (pred | gt).float().sum(dim=(1, 2))
    eps = 1e-6
    return ((inter + eps) / (union + eps))


def dice_loss_logits(logits, targets, smooth=1.0):
    # logits: (B,N,H,W), targets: (B,N,H,W) float
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = (2 * inter + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


def focal_loss_logits(logits, targets, alpha=0.25, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    pt = torch.exp(-bce)
    loss = alpha * ((1 - pt) ** gamma) * bce
    return loss.mean()


def compute_mask_iou_target(logits, gt_masks):
    # Compute IoU between sigmoid(logits)>0.5 and gt per sample per mask candidate
    probs = torch.sigmoid(logits)
    B, N, H, W = probs.shape
    iou_targets = torch.zeros((B, N), device=probs.device)
    for b in range(B):
        for n in range(N):
            pred_bin = (probs[b, n] > 0.5)
            gt = gt_masks[b].bool()
            inter = (pred_bin & gt).float().sum()
            union = (pred_bin | gt).float().sum()
            iou_targets[b, n] = (inter + 1e-6) / (union + 1e-6)
    return iou_targets


def combined_loss(pred_logits, gt_masks, pred_iou, iou_weight=0.2, dice_w=1.0, focal_w=0.5):
    """
    pred_logits: (B,N,H,W)
    gt_masks: (B,H,W) float 0/1
    pred_iou: (B,N) predicted IoU scores (logits or floats)
    """
    B, N, H, W = pred_logits.shape
    # expand GT to (B,N,H,W)
    gt_expand = gt_masks.unsqueeze(1).expand(-1, N, -1, -1).float()

    # Dice + focal on logits
    d_loss = dice_loss_logits(pred_logits, gt_expand)
    f_loss = focal_loss_logits(pred_logits, gt_expand)

    # IoU supervision
    iou_targets = compute_mask_iou_target(pred_logits, gt_masks).detach()  # (B,N)
    iou_loss = nn.functional.mse_loss(pred_iou, iou_targets)

    total = dice_w * d_loss + focal_w * f_loss + iou_weight * iou_loss
    metrics = {'dice': d_loss.item(), 'focal': f_loss.item(), 'iou_pred': iou_loss.item(), 'total': total.item()}
    return total, metrics


# -------------------------
# Prompt sampling utilities
# -------------------------
def sample_point_on_mask(mask):
    # mask: numpy or tensor HxW binary
    if isinstance(mask, torch.Tensor):
        arr = mask.cpu().numpy()
    else:
        arr = mask
    ys, xs = np.where(arr > 0)
    if len(xs) == 0:
        h, w = arr.shape
        return np.array([w // 2, h // 2])  # fallback center
    idx = np.random.randint(len(xs))
    return np.array([xs[idx], ys[idx]])


def sample_random_bg_point(mask):
    if isinstance(mask, torch.Tensor):
        arr = mask.cpu().numpy()
    else:
        arr = mask
    ys, xs = np.where(arr == 0)
    if len(xs) == 0:
        h, w = arr.shape
        return np.array([w // 2, h // 2])
    idx = np.random.randint(len(xs))
    return np.array([xs[idx], ys[idx]])


def sample_prompts_from_mask(mask, prob_bg=0.2):
    """
    Return a single point prompt (x,y) and label.
    With prob_bg, sample a background point for negative prompt.
    """
    if random.random() < prob_bg:
        pt = sample_random_bg_point(mask)
        label = 0
    else:
        pt = sample_point_on_mask(mask)
        label = 1
    return pt, label


# -------------------------
# Train & validate loops
# -------------------------
def train_one_epoch(model, loader, optimizer, device, epoch, prompt_K=1):
    model.train()
    running_loss = 0.0
    running_iou = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} train")

    for batch in pbar:
        images = batch['image'].to(device)          # (B,3,H,W)
        depths = batch['depth'].to(device)          # (B,1,H,W)
        labels = batch['labels'].to(device)         # (B,H,W)

        B, _, H, W = images.shape

        # Build point prompts per-sample (B, K, 2) and labels (B, K)
        points = []
        point_labels = []
        for b in range(B):
            mask_np = labels[b].cpu().numpy()
            if random.random() < 0.2:
                # sample box half the time (box mode)
                # compute bbox of mask or random crop
                ys, xs = np.where(mask_np > 0)
                if len(xs) > 0 and random.random() < 0.6:
                    x1, x2 = xs.min(), xs.max()
                    y1, y2 = ys.min(), ys.max()
                    # jitter bbox a bit
                    dx = max(1, int((x2 - x1) * 0.1))
                    dy = max(1, int((y2 - y1) * 0.1))
                    x1 = max(0, x1 - dx); x2 = min(W - 1, x2 + dx)
                    y1 = max(0, y1 - dy); y2 = min(H - 1, y2 + dy)
                    # represent bbox as [x1,y1,x2,y2] in predict_masks we accept boxes separately -> we'll just sample center point instead here
                    pt = np.array([(x1 + x2) // 2, (y1 + y2) // 2])
                    lbl = 1
                else:
                    pt, lbl = sample_prompts_from_mask(mask_np, prob_bg=0.2)
            else:
                pt, lbl = sample_prompts_from_mask(mask_np, prob_bg=0.2)
            points.append(pt)
            point_labels.append(lbl)

        point_coords = torch.tensor(np.stack(points)).unsqueeze(1).float().to(device)  # (B,1,2)
        point_labels = torch.tensor(np.array(point_labels)).unsqueeze(1).long().to(device)  # (B,1)

        # Forward
        pred_masks_logits, pred_iou = model.predict_masks(
            images, depths, point_coords, point_labels, multimask_output=True, return_logits=True
        )  # pred_masks_logits: (B, K, H_orig, W_orig) as logits

        # Loss
        loss, metrics = combined_loss(pred_masks_logits, labels, pred_iou)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # logging IoU (first predicted mask)
        with torch.no_grad():
            pred_bin = (torch.sigmoid(pred_masks_logits[:, 0]) > 0.5)
            iou_batch = binary_iou(pred_bin.float(), (labels > 0).float()).mean().item()

        running_loss += loss.item()
        running_iou += iou_batch

        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'iou': f"{iou_batch:.4f}"})

    avg_loss = running_loss / len(loader)
    avg_iou = running_iou / len(loader)
    return avg_loss, avg_iou


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    for batch in tqdm(loader, desc="Validation"):
        images = batch['image'].to(device)
        depths = batch['depth'].to(device)
        labels = batch['labels'].to(device)

        B, _, H, W = images.shape

        # sample prompts similarly as in training but deterministic (centroid)
        points = []
        point_labels = []
        for b in range(B):
            mask_np = labels[b].cpu().numpy()
            ys, xs = np.where(mask_np > 0)
            if len(xs) > 0:
                pt = np.array([int(xs.mean()), int(ys.mean())])
                lbl = 1
            else:
                pt = np.array([W // 2, H // 2])
                lbl = 0
            points.append(pt); point_labels.append(lbl)

        point_coords = torch.tensor(np.stack(points)).unsqueeze(1).float().to(device)
        point_labels = torch.tensor(np.array(point_labels)).unsqueeze(1).long().to(device)

        pred_masks_logits, pred_iou = model.predict_masks(
            images, depths, point_coords, point_labels, multimask_output=True, return_logits=True
        )

        loss, metrics = combined_loss(pred_masks_logits, labels, pred_iou)
        total_loss += loss.item()

        pred_bin = (torch.sigmoid(pred_masks_logits[:, 0]) > 0.5)
        iou_batch = binary_iou(pred_bin.float(), (labels > 0).float()).mean().item()
        total_iou += iou_batch

    avg_loss = total_loss / len(loader)
    avg_iou = total_iou / len(loader)
    return avg_loss, avg_iou


# -------------------------
# Main training entrypoint
# -------------------------
def main():
    # hyperparams
    batch_size = 4
    num_epochs = 20
    lr = 1e-4
    num_workers = 4

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:", device)

    # dataloaders using your get_dataloaders (modify if name differs)
    train_loader, val_loader = get_dataloaders(data_dir='data/nyu_depth_v2', batch_size=batch_size, num_workers=num_workers)

    model = SAMDepthFusion(
        sam_checkpoint='models/sam_vit_b_01ec64.pth',
        model_type='vit_b',
        freeze_sam=True,
        img_size=1024
    ).to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

    # prepare outputs
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"outputs/training_{stamp}"
    os.makedirs(out_dir, exist_ok=True)
    best_val = 0.0

    for epoch in range(1, num_epochs + 1):
        train_loss, train_iou = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, val_iou = validate(model, val_loader, device)
        scheduler.step(val_iou)

        print(f"Epoch {epoch}: train_loss {train_loss:.4f} train_iou {train_iou:.4f} | val_loss {val_loss:.4f} val_iou {val_iou:.4f}")

        # save
        ck = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_iou': val_iou
        }
        torch.save(ck, os.path.join(out_dir, 'latest_model.pth'))
        if val_iou > best_val:
            best_val = val_iou
            torch.save(ck, os.path.join(out_dir, 'best_model.pth'))
            print("Saved best model.")

    print("Training finished. Best val IoU:", best_val)


if __name__ == "__main__":
    main()
