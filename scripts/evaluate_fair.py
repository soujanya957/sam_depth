#!/usr/bin/env python3
"""
Fair evaluation script for SAM vs SAM + Depth fusion

Key fixes and improvements:
- Unified preprocessing so both baseline SAM and fusion get the same image / coordinate system.
- Ensures SAM predictor receives uint8 HWC as required by segment_anything.
- Ensures fusion model receives the same image (as a float CHW tensor) that it expects.
- Postprocesses / resizes fusion masks to the original image size (so IoU is computed on same grid).
- Handles multimask outputs consistently (choose highest-score mask).
- Fixes empty-mask edge case: if both GT and prediction are empty => IoU/Dice/Precision/Recall/F1 = 1.0.
- Better defensive checks & optional debug prints.
"""

import os
import sys
from pathlib import Path
import random

import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt

# segment_anything imports (assumes installed)
from segment_anything import sam_model_registry, SamPredictor

# local imports
sys.path.append('scripts')
from nyu_dataset import NYUDepthV2Dataset
from sam_depth_fusion import SAMDepthFusion

# ---------------------------
# Utility / preprocessing
# ---------------------------

def to_uint8_hwc(image_tensor):
    """
    Convert a CHW float tensor (0..1) or numpy (C,H,W) to uint8 HWC for SamPredictor.set_image
    Accepts:
      - torch.Tensor (C,H,W) or (H,W,C)
      - numpy arrays
    Returns uint8 numpy HWC
    """
    if isinstance(image_tensor, torch.Tensor):
        img = image_tensor.detach().cpu().numpy()
    else:
        img = np.array(image_tensor)

    # If CHW -> HWC
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))

    # If floats 0..1 convert to 0..255
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = img.astype(np.uint8)

    # Ensure 3-channel (if grayscale expand)
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)

    return img


def resize_mask_to(mask_np, target_size):
    """
    Resize a binary mask numpy array to target_size (h, w) using nearest neighbor.
    mask_np: 2D numpy array (H_src, W_src) or boolean
    target_size: (H_target, W_target)
    """
    if mask_np.dtype == np.bool_:
        mode = "1"
        pil_mode = Image.NEAREST
    else:
        mode = None
        pil_mode = Image.NEAREST

    pil = Image.fromarray((mask_np.astype(np.uint8) * 255))
    pil_resized = pil.resize((target_size[1], target_size[0]), resample=Image.NEAREST)
    arr = np.array(pil_resized).astype(np.uint8)
    # Convert back to boolean mask
    return (arr > 127).astype(np.uint8)


# ---------------------------
# Metrics
# ---------------------------

def compute_metrics(pred_mask, gt_mask, threshold=0.5):
    """
    Compute IoU, Dice, Precision, Recall, F1 between two masks.
    pred_mask and gt_mask are either numpy arrays or torch tensors. They will be interpreted as binary.
    Important: if both are empty (no object), return perfect scores (1.0).
    """
    # Convert to torch bool tensors on CPU
    if isinstance(pred_mask, np.ndarray):
        pred = torch.from_numpy(pred_mask).to(torch.bool)
    else:
        pred = pred_mask.detach().cpu().to(torch.bool)

    if isinstance(gt_mask, np.ndarray):
        gt = torch.from_numpy(gt_mask).to(torch.bool)
    else:
        gt = gt_mask.detach().cpu().to(torch.bool)

    pred = pred.flatten()
    gt = gt.flatten()

    # Empty mask case: if both empty, perfect score
    if gt.sum() == 0 and pred.sum() == 0:
        return {'iou': 1.0, 'dice': 1.0, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

    tp = (pred & gt).sum().float()
    fp = (pred & ~gt).sum().float()
    fn = (~pred & gt).sum().float()

    # Avoid division by zero in denominators with eps
    eps = 1e-7
    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps) if (tp + fp) > 0 else torch.tensor(0.0)
    recall = (tp + eps) / (tp + fn + eps) if (tp + fn) > 0 else torch.tensor(0.0)
    f1 = 2 * (precision * recall) / (precision + recall + eps) if (precision + recall) > 0 else torch.tensor(0.0)

    return {
        'iou': float(iou.item()),
        'dice': float(dice.item()),
        'precision': float(precision.item()),
        'recall': float(recall.item()),
        'f1': float(f1.item())
    }


# ---------------------------
# Point sampling
# ---------------------------

def sample_point_from_mask(mask, strategy='random'):
    """
    Sample a point from ground truth mask.
    mask: numpy 2D binary (H,W) or torch tensor
    Returns point as numpy array [[x, y]] (pixel coordinates, ints)
    If mask empty -> image center fallback
    """
    if isinstance(mask, torch.Tensor):
        mask_np = mask.detach().cpu().numpy()
    else:
        mask_np = np.array(mask)

    h, w = mask_np.shape[:2]
    ys, xs = np.where(mask_np > 0)
    if len(ys) == 0:
        return np.array([[w // 2, h // 2]])  # x, y

    if strategy == 'random':
        idx = np.random.randint(len(ys))
        return np.array([[int(xs[idx]), int(ys[idx])]])
    elif strategy == 'centroid':
        return np.array([[int(xs.mean()), int(ys.mean())]])
    elif strategy == 'center':
        x_center = (int(xs.min()) + int(xs.max())) // 2
        y_center = (int(ys.min()) + int(ys.max())) // 2
        return np.array([[x_center, y_center]])
    else:
        # default fallback to random
        idx = np.random.randint(len(ys))
        return np.array([[int(xs[idx]), int(ys[idx])]])


# ---------------------------
# Evaluation loops
# ---------------------------

def get_best_mask_and_score_from_sam_predictor(predictor, point_coords, point_labels, multimask_output=True):
    """
    Run SamPredictor.predict and return (mask_bool_numpy, score_float)
    point_coords: numpy (N,2) absolute pixel coords
    point_labels: numpy (N,)
    """
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=multimask_output
    )
    # masks: (K, H, W) boolean numpy, scores: (K,)
    if isinstance(scores, np.ndarray) and scores.size > 0:
        best_idx = int(np.argmax(scores))
    else:
        best_idx = 0
    best_mask = masks[best_idx].astype(np.uint8)
    best_score = float(scores[best_idx]) if hasattr(scores, '__len__') and len(scores) > 0 else 0.0
    return best_mask, best_score


def postprocess_fusion_masks(pred_masks, orig_size):
    """
    pred_masks: can be
        (H, W)
        (1, H, W)
        (N, H, W)
        (B, 1, H, W)

    Returns:
        (H, W) numpy binary mask
    """
    import torch
    import torch.nn.functional as F

    # Convert to float tensor
    if isinstance(pred_masks, np.ndarray):
        pred_masks = torch.from_numpy(pred_masks)

    # Handle shape: (B, 1, H, W)
    if pred_masks.ndim == 4:
        # keep first batch & first mask
        pred_masks = pred_masks[0, 0]

    # Handle shape: (1, H, W)
    elif pred_masks.ndim == 3:
        pred_masks = pred_masks[0]

    # Now pred_masks is (H, W)
    mask = pred_masks.float().unsqueeze(0).unsqueeze(0)  # 1×1×H×W

    # Resize to original size
    mask = F.interpolate(mask, size=orig_size, mode='bilinear', align_corners=False)
    mask = mask.squeeze().cpu().numpy()

    # Binarize
    return (mask > 0.5).astype(np.uint8)


def evaluate_baseline_sam(sam_model, dataset, device, num_samples=100, prompt_strategy='random', num_points=1, debug=False):
    """Evaluate baseline SAM with consistent prompting and preprocessing."""
    print(f"\nEvaluating Baseline SAM (strategy: {prompt_strategy}, points: {num_points})...")
    predictor = SamPredictor(sam_model)
    metrics_list = []

    n = min(num_samples, len(dataset))
    for i in tqdm(range(n)):
        sample = dataset[i]

        # get image as float CHW (0..1)
        image_tensor = sample['image']  # torch tensor CHW float 0..1 or dataset-specific
        if isinstance(image_tensor, torch.Tensor):
            img_chw = image_tensor
        else:
            img_chw = torch.from_numpy(image_tensor).float()

        # Prepare image for SAM predictor (uint8 HWC)
        image_uint8 = to_uint8_hwc(img_chw)

        # ground truth mask (H, W) boolean
        gt_mask = (sample['labels'] > 0).cpu().numpy().astype(np.uint8)

        # Sample points from GT in absolute pixel coordinates
        input_point = sample_point_from_mask(gt_mask, strategy=prompt_strategy)
        # SamPredictor expects shape (N,2) as np.float32
        point_coords = input_point.astype(np.float32)
        point_labels = np.ones(point_coords.shape[0], dtype=np.int32)

        # run SAM predictor
        predictor.set_image(image_uint8)
        sam_mask, score = get_best_mask_and_score_from_sam_predictor(predictor, point_coords, point_labels, multimask_output=True)

        # Ensure same dtype and size as gt
        sam_mask_bin = resize_mask_to(sam_mask, gt_mask.shape) if sam_mask.shape != gt_mask.shape else sam_mask.astype(np.uint8)
        sam_metrics = compute_metrics(sam_mask_bin, gt_mask)
        metrics_list.append(sam_metrics)

        if debug and i == 0:
            print("DEBUG baseline sample 0 shapes:",
                  "image_uint8", image_uint8.shape,
                  "gt_mask", gt_mask.shape,
                  "sam_mask", sam_mask_bin.shape)

    # Average metrics
    avg_metrics = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0].keys()}
    return avg_metrics, metrics_list


def evaluate_sam_depth(fusion_model, dataset, device, num_samples=100, prompt_strategy='random', num_points=1, debug=False):
    """Evaluate SAM + Depth fusion with consistent prompting and preprocessing."""
    print(f"\nEvaluating SAM + Depth (strategy: {prompt_strategy}, points: {num_points})...")
    fusion_model.eval()
    metrics_list = []

    n = min(num_samples, len(dataset))
    for i in tqdm(range(n)):
        sample = dataset[i]

        # unify inputs
        # image: torch CHW (0..1)
        image_tensor = sample['image']
        if isinstance(image_tensor, np.ndarray):
            image_tensor = torch.from_numpy(image_tensor).float()
        image_tensor = image_tensor.to(device).unsqueeze(0)  # (1, C, H, W)

        # depth: (1, 1, H, W) or similar depending on dataset
        depth_tensor = sample['depth']
        if isinstance(depth_tensor, np.ndarray):
            depth_tensor = torch.from_numpy(depth_tensor).float()
        depth_tensor = depth_tensor.to(device).unsqueeze(0)

        # GT
        gt_mask = (sample['labels'] > 0).cpu().numpy().astype(np.uint8)
        orig_h, orig_w = gt_mask.shape

        # prompts in absolute pixel coords
        input_point = sample_point_from_mask(gt_mask, strategy=prompt_strategy)
        # Convert to torch coord format expected by fusion model: we assume absolute pixel coords (x,y)
        # We'll pass shape (1, N, 2) float tensor as point_coords and (1, N) as point_labels
        point_coords = torch.from_numpy(input_point.astype(np.float32)).unsqueeze(0).to(device)  # (1, N, 2)
        point_labels = torch.ones(1, point_coords.shape[1], dtype=torch.int32).to(device)

        # Inference with fusion model. We assume API:
        #   pred_masks, scores = fusion_model.predict_masks(image_tensor, depth_tensor, point_coords, point_labels, multimask_output=True, return_logits=False)
        # This is intentionally permissive; adjust if your API differs slightly.
        with torch.no_grad():
            try:
                pred_masks, scores = fusion_model.predict_masks(
                    image_tensor, depth_tensor, point_coords, point_labels,
                    multimask_output=True, return_logits=False
                )
            except TypeError:
                # Some implementations might return (masks,) or masks alone; handle both.
                out = fusion_model.predict_masks(image_tensor, depth_tensor, point_coords, point_labels)
                if isinstance(out, tuple) and len(out) >= 1:
                    pred_masks = out[0]
                    scores = out[1] if len(out) > 1 else None
                else:
                    pred_masks = out
                    scores = None

        # Postprocess fusion mask to original resolution
        fusion_mask_bin = postprocess_fusion_masks(pred_masks, (orig_h, orig_w))

        # Compute metrics
        metrics = compute_metrics(fusion_mask_bin, gt_mask)
        metrics_list.append(metrics)

        if debug and i == 0:
            # Debug info to ensure consistent preprocessing
            print("DEBUG fusion sample 0 shapes:",
                  "image_tensor", image_tensor.shape,
                  "depth_tensor", depth_tensor.shape,
                  "point_coords", point_coords.shape,
                  "fusion_mask", fusion_mask_bin.shape)

    avg_metrics = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0].keys()}
    return avg_metrics, metrics_list


# ---------------------------
# Visualization & plotting
# ---------------------------

def create_comparison_visualization(sam_model, fusion_model, dataset, device, output_path, num_samples=6, prompt_strategy='random'):
    """
    Create a side-by-side comparison visualization.
    """
    print("\nCreating comparison visualizations...")
    predictor = SamPredictor(sam_model)
    fusion_model.eval()

    num_samples = min(num_samples, len(dataset))
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4 * num_samples))

    indices = np.random.choice(len(dataset), num_samples, replace=False)
    for row, idx in enumerate(indices):
        sample = dataset[idx]
        # original image and gt
        img_chw = sample['image']
        if isinstance(img_chw, torch.Tensor):
            img_chw = img_chw.cpu()
        img_np = np.transpose(np.array(img_chw), (1, 2, 0))  # H, W, C (0..1)
        image_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
        gt_mask = (sample['labels'] > 0).cpu().numpy().astype(np.uint8)
        orig_h, orig_w = gt_mask.shape

        # sample prompt
        input_point = sample_point_from_mask(gt_mask, strategy=prompt_strategy)
        point_coords_np = input_point.astype(np.float32)
        point_labels_np = np.ones(point_coords_np.shape[0], dtype=np.int32)

        # Baseline SAM
        predictor.set_image(image_uint8)
        sam_mask, sam_score = get_best_mask_and_score_from_sam_predictor(predictor, point_coords_np, point_labels_np, multimask_output=True)
        sam_mask_bin = resize_mask_to(sam_mask, (orig_h, orig_w)) if sam_mask.shape != (orig_h, orig_w) else sam_mask

        # SAM+Depth
        image_tensor = torch.from_numpy(np.transpose(img_np, (2, 0, 1))).unsqueeze(0).float().to(device)
        depth_tensor = sample['depth']
        if isinstance(depth_tensor, np.ndarray):
            depth_tensor = torch.from_numpy(depth_tensor).float()
        depth_tensor = depth_tensor.unsqueeze(0).to(device)
        point_coords_t = torch.from_numpy(point_coords_np.astype(np.float32)).unsqueeze(0).to(device)
        point_labels_t = torch.ones(1, point_coords_t.shape[1], dtype=torch.int32).to(device)

        with torch.no_grad():
            try:
                pred_masks, scores = fusion_model.predict_masks(image_tensor, depth_tensor, point_coords_t, point_labels_t, multimask_output=True, return_logits=False)
            except TypeError:
                out = fusion_model.predict_masks(image_tensor, depth_tensor, point_coords_t, point_labels_t)
                pred_masks = out[0] if isinstance(out, (list, tuple)) else out

        fusion_mask_bin = postprocess_fusion_masks(pred_masks, (orig_h, orig_w))

        # Plotting
        ax0 = axes[row, 0] if num_samples > 1 else axes[0]
        ax1 = axes[row, 1] if num_samples > 1 else axes[1]
        ax2 = axes[row, 2] if num_samples > 1 else axes[2]
        ax3 = axes[row, 3] if num_samples > 1 else axes[3]
        ax4 = axes[row, 4] if num_samples > 1 else axes[4]

        ax0.imshow(image_uint8)
        ax0.scatter(input_point[:, 0], input_point[:, 1], c='lime', s=200, marker='*', edgecolors='black', linewidths=2)
        ax0.set_title(f'RGB + Prompt\n({prompt_strategy} point)')
        ax0.axis('off')

        ax1.imshow(sample['depth'][0].cpu().numpy(), cmap='plasma')
        ax1.set_title('Depth Map')
        ax1.axis('off')

        ax2.imshow(image_uint8)
        ax2.imshow(gt_mask, alpha=0.5, cmap='Reds')
        ax2.set_title('Ground Truth')
        ax2.axis('off')

        sam_iou = compute_metrics(sam_mask_bin, gt_mask)['iou']
        ax3.imshow(image_uint8)
        ax3.imshow(sam_mask_bin, alpha=0.5, cmap='Blues')
        ax3.set_title(f'Baseline SAM\nIoU: {sam_iou:.3f}')
        ax3.axis('off')

        fusion_iou = compute_metrics(fusion_mask_bin, gt_mask)['iou']
        ax4.imshow(image_uint8)
        ax4.imshow(fusion_mask_bin, alpha=0.5, cmap='Greens')
        ax4.set_title(f'SAM + Depth\nIoU: {fusion_iou:.3f}')
        ax4.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Comparison saved to {output_path}")


def plot_metric_distributions(baseline_metrics, fusion_metrics, output_path):
    """
    Plot distributions for metrics arrays (lists of dicts).
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    metrics = ['iou', 'dice', 'precision', 'recall', 'f1']

    for i, metric in enumerate(metrics):
        baseline_vals = np.array([m[metric] for m in baseline_metrics])
        fusion_vals = np.array([m[metric] for m in fusion_metrics])

        axes[i].hist(baseline_vals, bins=20, alpha=0.5, label='Baseline SAM')
        axes[i].hist(fusion_vals, bins=20, alpha=0.5, label='SAM + Depth')
        axes[i].axvline(baseline_vals.mean(), color='blue', linestyle='--', linewidth=2)
        axes[i].axvline(fusion_vals.mean(), color='green', linestyle='--', linewidth=2)
        axes[i].set_xlabel(metric.upper())
        axes[i].set_ylabel('Count')
        axes[i].set_title(f'{metric.upper()} Distribution')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Metric distributions saved to {output_path}")


# ---------------------------
# Main
# ---------------------------

def main():
    # Config
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    num_eval_samples = 100
    prompt_strategy = 'random'  # 'random', 'centroid', 'center'
    num_points = 1
    debug_first_sample = False

    data_dir = 'data/nyu_depth_v2'
    sam_checkpoint = 'models/sam_vit_b_01ec64.pth'
    outputs_dir = 'outputs'
    os.makedirs(outputs_dir, exist_ok=True)

    # Dataset
    print("Loading dataset...")
    val_dataset = NYUDepthV2Dataset(
        data_dir=data_dir,
        split='val',
        transform=None,
        target_size=(480, 640)  # ensure dataset outputs consistent sizes
    )

    # Baseline SAM
    print("Loading baseline SAM model...")
    sam_baseline = sam_model_registry['vit_b'](checkpoint=sam_checkpoint)
    sam_baseline.to(device)
    sam_baseline.eval()

    # Load SAM+Depth fusion wrapper and checkpoint
    print("Loading SAM+Depth fusion model wrapper...")
    fusion_model = SAMDepthFusion(
        sam_checkpoint=sam_checkpoint,
        model_type='vit_b',
        freeze_sam=True
    )

    # Find latest training dir inside outputs/
    training_dirs = sorted([d for d in os.listdir('outputs') if d.startswith('training_')])
    if not training_dirs:
        raise RuntimeError("No training outputs found in outputs/. Train model first or place checkpoints under outputs/training_*")

    latest_training = os.path.join('outputs', training_dirs[-1])
    checkpoint_path = os.path.join(latest_training, 'best_model.pth')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(latest_training, 'latest_model.pth')
    print("Loading checkpoint:", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # Expect checkpoint contains 'model_state_dict' key
    if 'model_state_dict' in checkpoint:
        fusion_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # Accept direct state dict
        fusion_model.load_state_dict(checkpoint)
    fusion_model.to(device)
    fusion_model.eval()

    # Evaluate baseline and fusion
    baseline_metrics, baseline_list = evaluate_baseline_sam(
        sam_baseline, val_dataset, device,
        num_samples=num_eval_samples,
        prompt_strategy=prompt_strategy,
        num_points=num_points,
        debug=debug_first_sample
    )

    fusion_metrics, fusion_list = evaluate_sam_depth(
        fusion_model, val_dataset, device,
        num_samples=num_eval_samples,
        prompt_strategy=prompt_strategy,
        num_points=num_points,
        debug=debug_first_sample
    )

    # Print summary table
    print("\n" + "="*60)
    print("FAIR EVALUATION RESULTS")
    print("="*60)
    print(f"Prompt Strategy: {prompt_strategy}, Number of Points: {num_points}, Samples: {num_eval_samples}")
    print(f"\n{'Metric':<12} {'Baseline SAM':<15} {'SAM + Depth':<15} {'Improvement':<15}")
    print("-" * 60)
    for metric in ['iou', 'dice', 'precision', 'recall', 'f1']:
        b = baseline_metrics[metric]
        f = fusion_metrics[metric]
        diff = f - b
        pct = (diff / (b + 1e-9)) * 100.0
        print(f"{metric.upper():<12} {b:<15.4f} {f:<15.4f} {diff:+.4f} ({pct:+.1f}%)")

    # Basic stats
    print("\n" + "="*60)
    print("SAMPLE STATISTICS (IoU)")
    print("="*60)
    bvals = np.array([m['iou'] for m in baseline_list])
    fvals = np.array([m['iou'] for m in fusion_list])
    print(f"Baseline: {bvals.mean():.4f} ± {bvals.std():.4f}")
    print(f"Fusion:   {fvals.mean():.4f} ± {fvals.std():.4f}")

    # Visuals
    comparison_path = os.path.join(latest_training, 'fair_comparison_results.png')
    create_comparison_visualization(
        sam_baseline, fusion_model, val_dataset, device,
        comparison_path, num_samples=6, prompt_strategy=prompt_strategy
    )

    distribution_path = os.path.join(latest_training, 'metric_distributions.png')
    plot_metric_distributions(baseline_list, fusion_list, distribution_path)

    print("\n✓ Fair evaluation complete! Results saved in:", latest_training)


if __name__ == "__main__":
    main()
