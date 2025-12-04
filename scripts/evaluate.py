"""
Evaluation script for SAM + Depth Fusion
Compare baseline SAM vs SAM+Depth on validation set
"""

import os
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
import sys
sys.path.append('scripts')
from nyu_dataset import NYUDepthV2Dataset
from sam_depth_fusion import SAMDepthFusion


def compute_metrics(pred_mask, gt_mask, threshold=0.5):
    """
    Compute multiple segmentation metrics
    
    Returns:
        dict with IoU, Dice, Precision, Recall, F1
    """
    if pred_mask.dtype == torch.float:
        pred_mask = pred_mask > threshold
    if gt_mask.dtype != torch.bool:
        gt_mask = gt_mask > 0
    
    # Flatten
    pred = pred_mask.flatten()
    gt = gt_mask.flatten()
    
    # True positives, false positives, false negatives
    tp = (pred & gt).sum().float()
    fp = (pred & ~gt).sum().float()
    fn = (~pred & gt).sum().float()
    tn = (~pred & ~gt).sum().float()
    
    # Metrics
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    return {
        'iou': iou.item(),
        'dice': dice.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item()
    }


def evaluate_baseline_sam(sam_model, dataset, device, num_samples=100):
    """Evaluate baseline SAM (no depth)"""
    print("\nEvaluating Baseline SAM...")
    
    predictor = SamPredictor(sam_model)
    
    metrics_list = []
    
    for i in tqdm(range(min(num_samples, len(dataset)))):
        sample = dataset[i]
        
        # Get data
        image = sample['image'].numpy().transpose(1, 2, 0)  # (H, W, 3)
        image_uint8 = (image * 255).astype(np.uint8)
        gt_mask = sample['labels'] > 0
        
        # SAM inference
        predictor.set_image(image_uint8)
        
        # Use center point as prompt
        h, w = image.shape[:2]
        input_point = np.array([[w//2, h//2]])
        input_label = np.array([1])
        
        masks, scores, logits = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        
        # Use best mask (highest score)
        best_mask = masks[scores.argmax()]
        pred_mask = torch.from_numpy(best_mask)
        
        # Compute metrics
        metrics = compute_metrics(pred_mask, gt_mask)
        metrics_list.append(metrics)
    
    # Average metrics
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in metrics_list])
    
    return avg_metrics


def evaluate_sam_depth(model, dataset, device, num_samples=100):
    """Evaluate SAM + Depth fusion"""
    print("\nEvaluating SAM + Depth...")
    
    model.eval()
    metrics_list = []
    
    for i in tqdm(range(min(num_samples, len(dataset)))):
        sample = dataset[i]
        
        # Get data
        image = sample['image'].unsqueeze(0).to(device)
        depth = sample['depth'].unsqueeze(0).to(device)
        gt_mask = sample['labels'] > 0
        
        # Prepare prompt
        h, w = image.shape[2:]
        point_coords = torch.tensor([[[w//2, h//2]]]).float().to(device)
        point_labels = torch.ones(1, 1).to(device)
        
        # Inference
        with torch.no_grad():
            pred_masks, _ = model.predict_masks(
                image, depth, point_coords, point_labels,
                multimask_output=True, return_logits=False
            )
        
        # Use first mask
        pred_mask = pred_masks[0, 0].cpu()
        
        # Compute metrics
        metrics = compute_metrics(pred_mask, gt_mask)
        metrics_list.append(metrics)
    
    # Average metrics
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in metrics_list])
    
    return avg_metrics


def create_comparison_visualization(sam_model, fusion_model, dataset, device, 
                                   output_path, num_samples=5):
    """Create side-by-side comparison visualization"""
    print("\nCreating comparison visualizations...")
    
    predictor = SamPredictor(sam_model)
    fusion_model.eval()
    
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4*num_samples))
    
    # Sample random indices
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    for row, idx in enumerate(indices):
        sample = dataset[idx]
        
        # RGB image
        image_np = sample['image'].numpy().transpose(1, 2, 0)
        image_uint8 = (image_np * 255).astype(np.uint8)
        
        # Depth
        depth_np = sample['depth'][0].numpy()
        
        # Ground truth
        gt_mask = (sample['labels'] > 0).numpy()
        
        # Baseline SAM prediction
        predictor.set_image(image_uint8)
        h, w = image_np.shape[:2]
        input_point = np.array([[w//2, h//2]])
        input_label = np.array([1])
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        sam_mask = masks[scores.argmax()]
        
        # SAM + Depth prediction
        image_t = sample['image'].unsqueeze(0).to(device)
        depth_t = sample['depth'].unsqueeze(0).to(device)
        point_coords = torch.tensor([[[w//2, h//2]]]).float().to(device)
        point_labels = torch.ones(1, 1).to(device)
        
        with torch.no_grad():
            fusion_masks, _ = fusion_model.predict_masks(
                image_t, depth_t, point_coords, point_labels,
                multimask_output=True, return_logits=False
            )
        fusion_mask = fusion_masks[0, 0].cpu().numpy()
        
        # Plot
        axes[row, 0].imshow(image_uint8)
        axes[row, 0].scatter([w//2], [h//2], c='red', s=100, marker='*')
        axes[row, 0].set_title('RGB + Prompt')
        axes[row, 0].axis('off')
        
        axes[row, 1].imshow(depth_np, cmap='plasma')
        axes[row, 1].set_title('Depth Map')
        axes[row, 1].axis('off')
        
        axes[row, 2].imshow(image_uint8)
        axes[row, 2].imshow(gt_mask, alpha=0.5, cmap='Reds')
        axes[row, 2].set_title('Ground Truth')
        axes[row, 2].axis('off')
        
        # Compute IoU for SAM
        sam_iou = compute_metrics(torch.from_numpy(sam_mask), 
                                  torch.from_numpy(gt_mask))['iou']
        axes[row, 3].imshow(image_uint8)
        axes[row, 3].imshow(sam_mask, alpha=0.5, cmap='Blues')
        axes[row, 3].set_title(f'SAM (IoU: {sam_iou:.3f})')
        axes[row, 3].axis('off')
        
        # Compute IoU for SAM+Depth
        fusion_iou = compute_metrics(torch.from_numpy(fusion_mask), 
                                     torch.from_numpy(gt_mask))['iou']
        axes[row, 4].imshow(image_uint8)
        axes[row, 4].imshow(fusion_mask, alpha=0.5, cmap='Greens')
        axes[row, 4].set_title(f'SAM+Depth (IoU: {fusion_iou:.3f})')
        axes[row, 4].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Comparison saved to {output_path}")


def main():
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load validation dataset
    print("\nLoading validation dataset...")
    val_dataset = NYUDepthV2Dataset(
        data_dir='data/nyu_depth_v2',
        split='val',
        transform=None,
        target_size=(480, 640)
    )
    
    # Load baseline SAM
    print("\nLoading baseline SAM...")
    sam_baseline = sam_model_registry['vit_b'](
        checkpoint='models/sam_vit_b_01ec64.pth'
    )
    sam_baseline.to(device)
    sam_baseline.eval()
    
    # Load trained SAM+Depth model
    print("\nLoading trained SAM+Depth model...")
    fusion_model = SAMDepthFusion(
        sam_checkpoint='models/sam_vit_b_01ec64.pth',
        model_type='vit_b',
        freeze_sam=True
    )
    
    # Find latest trained checkpoint
    training_dirs = sorted([d for d in os.listdir('outputs') 
                           if d.startswith('training_')])
    if not training_dirs:
        print("Error: No trained model found!")
        print("Please train the model first using: python scripts/train.py")
        return
    
    latest_training = os.path.join('outputs', training_dirs[-1])
    checkpoint_path = os.path.join(latest_training, 'best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(latest_training, 'latest_model.pth')
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    fusion_model.load_state_dict(checkpoint['model_state_dict'])
    fusion_model.to(device)
    fusion_model.eval()
    
    # Evaluate both models
    num_eval_samples = 100
    
    baseline_metrics = evaluate_baseline_sam(
        sam_baseline, val_dataset, device, num_eval_samples
    )
    
    fusion_metrics = evaluate_sam_depth(
        fusion_model, val_dataset, device, num_eval_samples
    )
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nBaseline SAM:")
    for metric, value in baseline_metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print(f"\nSAM + Depth:")
    for metric, value in fusion_metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print(f"\nImprovement:")
    for metric in baseline_metrics.keys():
        improvement = fusion_metrics[metric] - baseline_metrics[metric]
        pct_improvement = (improvement / baseline_metrics[metric]) * 100
        print(f"  {metric.upper()}: +{improvement:.4f} ({pct_improvement:+.1f}%)")
    
    # Create comparison visualization
    output_path = os.path.join(latest_training, 'comparison_results.png')
    create_comparison_visualization(
        sam_baseline, fusion_model, val_dataset, device, output_path, num_samples=5
    )
    
    print("\n" + "="*60)
    print("✓ Evaluation complete!")
    print(f"Results saved in: {latest_training}")


if __name__ == "__main__":
    main()