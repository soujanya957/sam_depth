#!/usr/bin/env python3
"""
Object-level training for SAM + Depth Fusion
Trains on individual objects, not entire rooms
"""

import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

import sys
sys.path.append('scripts')
from nyu_dataset import NYUDepthV2Dataset
from sam_depth_fusion import SAMDepthFusion


# -------------------------
# Loss functions
# -------------------------

def dice_loss_logits(logits, targets, smooth=1.0):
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


def size_regularization_loss(pred_logits, gt_masks, penalty_threshold=3.0):
    """
    Penalize predictions that are much larger than ground truth
    """
    pred_probs = torch.sigmoid(pred_logits)
    pred_size = pred_probs.sum(dim=(2, 3))  # (B, N)
    gt_size = gt_masks.sum(dim=(1, 2)).unsqueeze(1)  # (B, 1)
    
    # Penalize when prediction is >3x ground truth
    size_ratio = pred_size / (gt_size + 1e-6)
    size_penalty = torch.relu(size_ratio - penalty_threshold).mean()
    
    return size_penalty


def combined_loss(pred_logits, gt_masks, pred_iou, 
                 dice_w=1.0, focal_w=0.5, iou_w=0.2, size_w=0.3):
    """
    Combined loss with size regularization
    """
    B, N, H, W = pred_logits.shape
    gt_expand = gt_masks.unsqueeze(1).expand(-1, N, -1, -1).float()

    # Standard losses
    d_loss = dice_loss_logits(pred_logits, gt_expand)
    f_loss = focal_loss_logits(pred_logits, gt_expand)
    
    # IoU prediction
    iou_targets = compute_mask_iou_target(pred_logits, gt_masks).detach()
    iou_loss = nn.functional.mse_loss(pred_iou, iou_targets)
    
    # Size regularization (prevent over-segmentation)
    size_loss = size_regularization_loss(pred_logits, gt_masks)

    total = dice_w * d_loss + focal_w * f_loss + iou_w * iou_loss + size_w * size_loss
    
    metrics = {
        'dice': d_loss.item(),
        'focal': f_loss.item(),
        'iou_pred': iou_loss.item(),
        'size_reg': size_loss.item(),
        'total': total.item()
    }
    return total, metrics


def binary_iou(pred_mask, gt_mask):
    pred = pred_mask.bool()
    gt = gt_mask.bool()
    inter = (pred & gt).float().sum(dim=(1, 2))
    union = (pred | gt).float().sum(dim=(1, 2))
    return ((inter + 1e-6) / (union + 1e-6)).mean()


# -------------------------
# Object-level data extraction
# -------------------------

def get_object_mask(labels, prefer_small_objects=True):
    """
    Extract individual object mask from NYU labels
    
    NYU label ranges (approximate):
    0: unlabeled/background
    1-2: floor
    3-5: walls  
    6-10: ceiling/architectural
    11-894: objects (furniture, items, etc.)
    
    Strategy: Focus on actual objects, not rooms
    """
    unique_labels = torch.unique(labels)
    
    # Prioritize object-level labels (not floor/wall/ceiling)
    object_labels = [l.item() for l in unique_labels if 10 < l < 300]
    
    # If no objects, fall back to any non-background
    if len(object_labels) == 0:
        object_labels = [l.item() for l in unique_labels if l > 0]
    
    if len(object_labels) == 0:
        # Last resort: use all non-zero
        return (labels > 0).float(), 0
    
    # Filter by size if requested (prefer smaller objects)
    if prefer_small_objects and len(object_labels) > 1:
        label_sizes = []
        for lbl in object_labels:
            size = (labels == lbl).sum().item()
            label_sizes.append((lbl, size))
        
        # Sort by size, prefer medium-sized objects (100-10000 pixels)
        label_sizes = [(l, s) for l, s in label_sizes if 100 < s < 10000]
        
        if len(label_sizes) > 0:
            # Randomly pick from medium-sized objects
            chosen_label = random.choice(label_sizes)[0]
        else:
            # Fall back to any object
            chosen_label = random.choice(object_labels)
    else:
        chosen_label = random.choice(object_labels)
    
    object_mask = (labels == chosen_label).float()
    return object_mask, chosen_label


def sample_point_from_mask(mask_np, strategy='random'):
    """Sample a point from binary mask"""
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        h, w = mask_np.shape
        return np.array([w // 2, h // 2])
    
    if strategy == 'random':
        idx = np.random.randint(len(xs))
        return np.array([xs[idx], ys[idx]])
    elif strategy == 'center':
        return np.array([int(xs.mean()), int(ys.mean())])
    else:
        idx = np.random.randint(len(xs))
        return np.array([xs[idx], ys[idx]])


# -------------------------
# Training loop
# -------------------------

def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    running_iou = 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        depths = batch['depth'].to(device)
        labels = batch['labels'].to(device)
        
        B, _, H, W = images.shape
        
        # Extract OBJECT-LEVEL masks and prompts
        gt_masks = []
        all_points = []
        all_labels = []
        
        for b in range(B):
            # Get single object mask
            obj_mask, obj_label = get_object_mask(labels[b], prefer_small_objects=True)
            gt_masks.append(obj_mask)
            
            # Sample point from object
            mask_np = obj_mask.cpu().numpy()
            
            # 80% positive prompts, 20% negative prompts
            if random.random() < 0.8:
                # Positive prompt (on object)
                pt = sample_point_from_mask(mask_np, strategy='random')
                lbl = 1
            else:
                # Negative prompt (background)
                bg_mask = 1 - mask_np
                if bg_mask.sum() > 0:
                    pt = sample_point_from_mask(bg_mask, strategy='random')
                    lbl = 0
                else:
                    pt = sample_point_from_mask(mask_np, strategy='random')
                    lbl = 1
            
            all_points.append(pt)
            all_labels.append(lbl)
        
        gt_masks = torch.stack(gt_masks).to(device)
        point_coords = torch.tensor(np.stack(all_points)).unsqueeze(1).float().to(device)
        point_labels = torch.tensor(all_labels).unsqueeze(1).long().to(device)
        
        # Forward pass
        pred_masks, pred_iou = model.predict_masks(
            images, depths, point_coords, point_labels,
            multimask_output=True, return_logits=True
        )
        
        # Compute loss
        loss, metrics = combined_loss(pred_masks, gt_masks, pred_iou)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Compute IoU for monitoring
        with torch.no_grad():
            pred_bin = (torch.sigmoid(pred_masks[:, 0]) > 0.5)
            iou = binary_iou(pred_bin, gt_masks > 0)
        
        running_loss += loss.item()
        running_iou += iou.item()
        
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'iou': f"{iou.item():.4f}",
            'size_reg': f"{metrics['size_reg']:.4f}"
        })
    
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
        
        gt_masks = []
        all_points = []
        all_labels = []
        
        for b in range(B):
            obj_mask, obj_label = get_object_mask(labels[b], prefer_small_objects=True)
            gt_masks.append(obj_mask)
            
            mask_np = obj_mask.cpu().numpy()
            pt = sample_point_from_mask(mask_np, strategy='center')
            all_points.append(pt)
            all_labels.append(1)
        
        gt_masks = torch.stack(gt_masks).to(device)
        point_coords = torch.tensor(np.stack(all_points)).unsqueeze(1).float().to(device)
        point_labels = torch.tensor(all_labels).unsqueeze(1).long().to(device)
        
        pred_masks, pred_iou = model.predict_masks(
            images, depths, point_coords, point_labels,
            multimask_output=True, return_logits=True
        )
        
        loss, _ = combined_loss(pred_masks, gt_masks, pred_iou)
        total_loss += loss.item()
        
        pred_bin = (torch.sigmoid(pred_masks[:, 0]) > 0.5)
        iou = binary_iou(pred_bin, gt_masks > 0)
        total_iou += iou.item()
    
    avg_loss = total_loss / len(loader)
    avg_iou = total_iou / len(loader)
    return avg_loss, avg_iou


# -------------------------
# Main
# -------------------------

def main():
    # Hyperparameters
    batch_size = 4
    num_epochs = 20
    lr = 1e-4
    num_workers = 4
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Create dataloaders
    print("\nLoading data...")
    from nyu_dataset import get_dataloaders
    train_loader, val_loader = get_dataloaders(
        data_dir='data/nyu_depth_v2',
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    # Create model
    print("\nCreating model...")
    model = SAMDepthFusion(
        sam_checkpoint='models/sam_vit_b_01ec64.pth',
        model_type='vit_b',
        freeze_sam=True,
        img_size=1024
    ).to(device)
    
    # Count parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total ({100*trainable/total:.1f}%)")
    
    # Optimizer & scheduler
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-2
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"outputs/training_object_level_{timestamp}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output directory: {out_dir}")
    
    # Training loop
    best_val_iou = 0.0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}
    
    print("\n" + "="*60)
    print("Starting Training (Object-Level)")
    print("="*60)
    
    for epoch in range(1, num_epochs + 1):
        train_loss, train_iou = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, val_iou = validate(model, val_loader, device)
        
        scheduler.step(val_iou)
        
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        
        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train: loss={train_loss:.4f}, IoU={train_iou:.4f}")
        print(f"  Val:   loss={val_loss:.4f}, IoU={val_iou:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_iou': val_iou,
        }
        torch.save(checkpoint, os.path.join(out_dir, 'latest_model.pth'))
        
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(checkpoint, os.path.join(out_dir, 'best_model.pth'))
            print(f"  ✓ Saved best model (IoU: {val_iou:.4f})")
        
        print("="*60)
    
    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, num_epochs + 1)
    
    ax1.plot(epochs, history['train_loss'], label='Train')
    ax1.plot(epochs, history['val_loss'], label='Val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs, history['train_iou'], label='Train')
    ax2.plot(epochs, history['val_iou'], label='Val')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('IoU')
    ax2.set_title('IoU Score')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=150)
    
    print(f"\n✓ Training complete!")
    print(f"  Best validation IoU: {best_val_iou:.4f}")
    print(f"  Models saved in: {out_dir}")


if __name__ == "__main__":
    main()