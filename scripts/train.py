"""
Training script for SAM + Depth Fusion
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# Import our modules
import sys
sys.path.append('scripts')
from nyu_dataset import get_dataloaders
from sam_depth_fusion import SAMDepthFusion


def compute_iou(pred_mask, gt_mask, threshold=0.5):
    """
    Compute IoU between predicted and ground truth masks
    
    Args:
        pred_mask: (B, H, W) predicted masks (0-1 or boolean)
        gt_mask: (B, H, W) ground truth masks (boolean or 0-1)
        threshold: threshold for binarizing predictions
    """
    if pred_mask.dtype == torch.float:
        pred_mask = pred_mask > threshold
    if gt_mask.dtype != torch.bool:
        gt_mask = gt_mask > 0
    
    intersection = (pred_mask & gt_mask).float().sum((1, 2))
    union = (pred_mask | gt_mask).float().sum((1, 2))
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean()


def dice_loss(pred, target, smooth=1.0):
    """
    Dice loss for segmentation
    """
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """
    Focal loss for handling class imbalance
    """
    bce_loss = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
    pt = torch.exp(-bce_loss)
    focal = alpha * (1 - pt) ** gamma * bce_loss
    return focal.mean()


def combined_loss(pred_masks, gt_masks, pred_iou, alpha=0.5, beta=0.3):
    """
    Combined loss: Dice + Focal + IoU prediction
    
    Args:
        pred_masks: (B, N, H, W) predicted mask logits
        gt_masks: (B, H, W) ground truth masks
        pred_iou: (B, N) predicted IoU scores
        alpha: weight for dice loss
        beta: weight for focal loss
    """
    B, N, H, W = pred_masks.shape
    
    # Expand gt_masks to match pred_masks
    gt_expanded = gt_masks.unsqueeze(1).expand(-1, N, -1, -1).float()
    
    # Compute losses
    d_loss = dice_loss(pred_masks, gt_expanded)
    f_loss = focal_loss(pred_masks, gt_expanded)
    
    # IoU prediction loss
    with torch.no_grad():
        pred_binary = torch.sigmoid(pred_masks) > 0.5
        true_iou = compute_iou(pred_binary.flatten(0, 1), 
                               gt_expanded.flatten(0, 1).bool())
    
    iou_loss = nn.functional.mse_loss(pred_iou.mean(), true_iou)
    
    total_loss = alpha * d_loss + beta * f_loss + 0.2 * iou_loss
    
    return total_loss, {
        'dice': d_loss.item(),
        'focal': f_loss.item(),
        'iou_pred': iou_loss.item(),
        'total': total_loss.item()
    }


def train_one_epoch(model, train_loader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    total_iou = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        image = batch['image'].to(device)
        depth = batch['depth'].to(device)
        labels = batch['labels'].to(device)
        
        # Create binary masks from labels (object vs background)
        gt_masks = (labels > 0).float()
        
        # Generate point prompts (center of image as simple prompt)
        B, _, H, W = image.shape
        point_coords = torch.tensor([[[W//2, H//2]]] * B).float().to(device)
        point_labels = torch.ones(B, 1).to(device)
        
        # Forward pass
        pred_masks, pred_iou = model.predict_masks(
            image, depth, point_coords, point_labels, 
            multimask_output=True, return_logits=True
        )
        
        # Compute loss
        loss, loss_dict = combined_loss(pred_masks, gt_masks, pred_iou)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Compute IoU for monitoring
        with torch.no_grad():
            pred_binary = torch.sigmoid(pred_masks[:, 0]) > 0.5  # Use first mask
            iou = compute_iou(pred_binary, gt_masks)
        
        total_loss += loss.item()
        total_iou += iou.item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'iou': f"{iou.item():.4f}"
        })
    
    avg_loss = total_loss / len(train_loader)
    avg_iou = total_iou / len(train_loader)
    
    return avg_loss, avg_iou


@torch.no_grad()
def validate(model, val_loader, device):
    """Validate the model"""
    model.eval()
    
    total_loss = 0
    total_iou = 0
    
    for batch in tqdm(val_loader, desc='Validation'):
        image = batch['image'].to(device)
        depth = batch['depth'].to(device)
        labels = batch['labels'].to(device)
        
        gt_masks = (labels > 0).float()
        
        B, _, H, W = image.shape
        point_coords = torch.tensor([[[W//2, H//2]]] * B).float().to(device)
        point_labels = torch.ones(B, 1).to(device)
        
        pred_masks, pred_iou = model.predict_masks(
            image, depth, point_coords, point_labels,
            multimask_output=True, return_logits=True
        )
        
        loss, _ = combined_loss(pred_masks, gt_masks, pred_iou)
        
        pred_binary = torch.sigmoid(pred_masks[:, 0]) > 0.5
        iou = compute_iou(pred_binary, gt_masks)
        
        total_loss += loss.item()
        total_iou += iou.item()
    
    avg_loss = total_loss / len(val_loader)
    avg_iou = total_iou / len(val_loader)
    
    return avg_loss, avg_iou


def main():
    # Hyperparameters
    batch_size = 4
    num_epochs = 20
    learning_rate = 1e-4
    num_workers = 4
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f'outputs/training_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load data
    print("\nLoading data...")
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
        freeze_sam=True  # Only train depth encoder + fusion
    )
    model = model.to(device)
    
    # Optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_iou': [],
        'val_loss': [],
        'val_iou': []
    }
    
    best_val_iou = 0.0
    
    print("\nStarting training...")
    print("="*60)
    
    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_iou = train_one_epoch(
            model, train_loader, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_iou = validate(model, val_loader, device)
        
        # Update scheduler
        scheduler.step(val_iou)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
        print(f"  Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
        
        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            checkpoint_path = os.path.join(output_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
            }, checkpoint_path)
            print(f"  ✓ Saved best model (IoU: {val_iou:.4f})")
        
        # Save latest model
        checkpoint_path = os.path.join(output_dir, 'latest_model.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_iou': val_iou,
        }, checkpoint_path)
        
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
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    print(f"\n✓ Training curves saved to {output_dir}/training_curves.png")
    
    print(f"\n✓ Training complete!")
    print(f"  Best validation IoU: {best_val_iou:.4f}")
    print(f"  Models saved in: {output_dir}")


if __name__ == "__main__":
    main()