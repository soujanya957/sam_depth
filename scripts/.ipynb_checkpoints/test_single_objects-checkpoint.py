"""
Test on individual objects to see if depth helps with object-level segmentation
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
import sys
sys.path.append('scripts')
from nyu_dataset import NYUDepthV2Dataset
from sam_depth_fusion import SAMDepthFusion

def test_single_objects():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load models
    sam_baseline = sam_model_registry['vit_b'](checkpoint='models/sam_vit_b_01ec64.pth')
    sam_baseline.to(device).eval()
    
    fusion_model = SAMDepthFusion('models/sam_vit_b_01ec64.pth', 'vit_b', freeze_sam=True)
    checkpoint = torch.load('outputs/training_object_level_20251115_180642/best_model.pth', map_location=device)
    fusion_model.load_state_dict(checkpoint['model_state_dict'])
    fusion_model.to(device).eval()
    
    # Load dataset
    dataset = NYUDepthV2Dataset('data/nyu_depth_v2', split='val', target_size=(480, 640))
    
    # Test cases - look for specific object IDs
    # NYU labels: 1-889 are objects, with categories like:
    # chair, table, bottle, box, cup, etc.
    
    predictor = SamPredictor(sam_baseline)
    
    print("Testing on individual objects...")
    print("="*60)
    
    for idx in range(20):  # Test first 20 samples
        sample = dataset[idx]
        labels = sample['labels'].numpy()
        
        # Find individual object instances (not floor/wall/ceiling)
        # Floor is usually label 1-2, wall is 3-5
        unique_labels = np.unique(labels)
        object_labels = [l for l in unique_labels if l > 5 and l < 100]  # Skip large structural elements
        
        if len(object_labels) == 0:
            continue
        
        print(f"\nSample {idx}: Found {len(object_labels)} objects")
        
        # Pick one object
        obj_label = object_labels[0]
        obj_mask = (labels == obj_label).astype(np.uint8)
        
        # Count pixels
        obj_size = obj_mask.sum()
        print(f"  Object label {obj_label}: {obj_size} pixels")
        
        # Skip if too small or too large
        if obj_size < 100 or obj_size > 50000:
            continue
        
        # Sample point from object center
        ys, xs = np.where(obj_mask > 0)
        center_x = int(xs.mean())
        center_y = int(ys.mean())
        
        # Get image
        image_np = sample['image'].numpy().transpose(1, 2, 0)
        image_uint8 = (np.clip(image_np, 0, 1) * 255).astype(np.uint8)
        
        # Test baseline SAM
        predictor.set_image(image_uint8)
        sam_masks, sam_scores, _ = predictor.predict(
            point_coords=np.array([[center_x, center_y]]),
            point_labels=np.array([1]),
            multimask_output=True
        )
        sam_mask = sam_masks[sam_scores.argmax()]
        
        # Test SAM+Depth
        image_t = sample['image'].unsqueeze(0).to(device)
        depth_t = sample['depth'].unsqueeze(0).to(device)
        point_coords = torch.tensor([[[center_x, center_y]]]).float().to(device)
        point_labels = torch.ones(1, 1).to(device)
        
        with torch.no_grad():
            fusion_masks, _ = fusion_model.predict_masks(
                image_t, depth_t, point_coords, point_labels,
                multimask_output=True, return_logits=False
            )
        fusion_mask = fusion_masks[0, 0].cpu().numpy() > 0.5
        
        # Compute IoU with ground truth object
        sam_iou = (sam_mask & obj_mask).sum() / ((sam_mask | obj_mask).sum() + 1e-6)
        fusion_iou = (fusion_mask & obj_mask).sum() / ((fusion_mask | obj_mask).sum() + 1e-6)
        
        # Compute how much each model "extends" beyond the object
        sam_overflow = (sam_mask & ~obj_mask).sum() / (obj_mask.sum() + 1e-6)
        fusion_overflow = (fusion_mask & ~obj_mask).sum() / (obj_mask.sum() + 1e-6)
        
        print(f"  SAM IoU: {sam_iou:.3f} | Overflow: {sam_overflow:.2f}x")
        print(f"  Fusion IoU: {fusion_iou:.3f} | Overflow: {fusion_overflow:.2f}x")
        
        if fusion_iou > sam_iou + 0.1:
            print(f"  ✓ FUSION BETTER by {(fusion_iou - sam_iou):.3f}")
        elif fusion_iou < sam_iou - 0.1:
            print(f"  ✗ SAM BETTER by {(sam_iou - fusion_iou):.3f}")
        
        # Visualize interesting cases
        if abs(fusion_iou - sam_iou) > 0.2:
            fig, axes = plt.subplots(1, 5, figsize=(20, 4))
            axes[0].imshow(image_uint8)
            axes[0].scatter([center_x], [center_y], c='red', s=100, marker='*')
            axes[0].set_title('RGB + Prompt')
            axes[0].axis('off')
            
            axes[1].imshow(sample['depth'][0].numpy(), cmap='plasma')
            axes[1].set_title('Depth')
            axes[1].axis('off')
            
            axes[2].imshow(image_uint8)
            axes[2].imshow(obj_mask, alpha=0.5, cmap='Reds')
            axes[2].set_title(f'Ground Truth Object\n{obj_size} pixels')
            axes[2].axis('off')
            
            axes[3].imshow(image_uint8)
            axes[3].imshow(sam_mask, alpha=0.5, cmap='Blues')
            axes[3].set_title(f'SAM\nIoU: {sam_iou:.3f}\nOverflow: {sam_overflow:.2f}x')
            axes[3].axis('off')
            
            axes[4].imshow(image_uint8)
            axes[4].imshow(fusion_mask, alpha=0.5, cmap='Greens')
            axes[4].set_title(f'SAM+Depth\nIoU: {fusion_iou:.3f}\nOverflow: {fusion_overflow:.2f}x')
            axes[4].axis('off')
            
            plt.tight_layout()
            plt.savefig(f'outputs/object_test_{idx}_label_{obj_label}.png', dpi=150)
            plt.close()
            print(f"  Saved visualization: outputs/object_test_{idx}_label_{obj_label}.png")

if __name__ == "__main__":
    test_single_objects()