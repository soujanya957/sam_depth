"""
Test Depth Anything V2 on real sample images
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from glob import glob
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

def test_depth_on_image(image_path, model, image_processor, device, output_dir):
    """Test Depth Anything on a single image"""
    
    # Load image
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)
    
    # Run depth estimation
    inputs = image_processor(images=img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth
    
    # Interpolate to original size
    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=img_np.shape[:2],
        mode="bicubic",
        align_corners=False,
    )
    
    depth_map = prediction.squeeze().cpu().numpy()
    
    # Normalize
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    
    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(img_np)
    axes[0].set_title("Input Image")
    axes[0].axis('off')
    
    im1 = axes[1].imshow(depth_normalized, cmap='plasma')
    axes[1].set_title("Depth Map (Plasma)")
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    
    im2 = axes[2].imshow(1 - depth_normalized, cmap='gray')
    axes[2].set_title("Inverse Depth (Closer = Brighter)")
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    
    plt.tight_layout()
    
    # Save
    img_name = os.path.basename(image_path).split('.')[0]
    output_path = os.path.join(output_dir, f"depth_{img_name}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save raw depth map
    depth_path = os.path.join(output_dir, f"depth_{img_name}.npy")
    np.save(depth_path, depth_map)
    
    return output_path, depth_path

def test_depth_anything():
    print("Testing Depth Anything V2 on Sample Images...")
    print("="*60)
    
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load Depth Anything V2
    print("\nLoading Depth Anything V2 model...")
    print("(First run will download model ~1.5GB)")
    
    model_name = "depth-anything/Depth-Anything-V2-Small-hf"
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    model.to(device)
    model.eval()
    print("✓ Depth Anything V2 loaded successfully")
    
    # Get sample images
    image_paths = sorted(glob("sample_images/*.jpg"))
    print(f"\nFound {len(image_paths)} sample images:")
    for path in image_paths:
        print(f"  - {os.path.basename(path)}")
    
    # Create output directory
    os.makedirs("outputs/depth_results", exist_ok=True)
    
    # Process each image
    print("\nProcessing images...")
    for image_path in image_paths:
        img_name = os.path.basename(image_path)
        print(f"\n  Processing {img_name}...")
        output_path, depth_path = test_depth_on_image(
            image_path, model, image_processor, device, "outputs/depth_results"
        )
        print(f"  ✓ Visualization: {output_path}")
        print(f"  ✓ Depth map: {depth_path}")
    
    print("\n" + "="*60)
    print("DEPTH ANYTHING V2 TEST COMPLETE! ✓")
    print("="*60)
    print(f"\nResults saved in: outputs/depth_results/")
    print(f"Generated {len(image_paths)} visualizations + depth maps")
    print("\nReady to integrate SAM + Depth Anything!")

if __name__ == "__main__":
    test_depth_anything()