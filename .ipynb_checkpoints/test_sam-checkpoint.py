"""
Test SAM on real sample images
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
import os
from glob import glob

def test_sam_on_image(image_path, predictor, output_dir):
    """Test SAM on a single image"""
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Set image for SAM
    predictor.set_image(image)
    
    # Use center point as prompt
    h, w = image.shape[:2]
    input_point = np.array([[w//2, h//2]])
    input_label = np.array([1])
    
    # Generate masks
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )
    
    # Visualize
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original
    axes[0].imshow(image)
    axes[0].scatter(input_point[:, 0], input_point[:, 1], c='red', s=200, marker='*')
    axes[0].set_title("Input Image + Point")
    axes[0].axis('off')
    
    # Three masks
    for i, (mask, score) in enumerate(zip(masks, scores)):
        axes[i+1].imshow(image)
        axes[i+1].imshow(mask, alpha=0.5, cmap='jet')
        axes[i+1].set_title(f"Mask {i+1} (score: {score:.3f})")
        axes[i+1].axis('off')
    
    plt.tight_layout()
    
    # Save
    img_name = os.path.basename(image_path).split('.')[0]
    output_path = os.path.join(output_dir, f"sam_{img_name}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path

def test_sam():
    print("Testing SAM on Sample Images...")
    print("="*60)
    
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load SAM
    print("\nLoading SAM model...")
    model_type = "vit_b"
    checkpoint = f"models/sam_{model_type}_01ec64.pth"
    
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print("✓ SAM model loaded successfully")
    
    # Get sample images
    image_paths = sorted(glob("sample_images/*.jpg"))
    print(f"\nFound {len(image_paths)} sample images:")
    for path in image_paths:
        print(f"  - {os.path.basename(path)}")
    
    # Create output directory
    os.makedirs("outputs/sam_results", exist_ok=True)
    
    # Process each image
    print("\nProcessing images...")
    for image_path in image_paths:
        img_name = os.path.basename(image_path)
        print(f"\n  Processing {img_name}...")
        output_path = test_sam_on_image(image_path, predictor, "outputs/sam_results")
        print(f"  ✓ Saved to {output_path}")
    
    print("\n" + "="*60)
    print("SAM TEST COMPLETE! ✓")
    print("="*60)
    print(f"\nResults saved in: outputs/sam_results/")
    print(f"Generated {len(image_paths)} visualizations")

if __name__ == "__main__":
    test_sam()