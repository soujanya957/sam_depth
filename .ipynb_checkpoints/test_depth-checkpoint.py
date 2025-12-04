"""
Test script to verify depth estimation (MiDaS) is working
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def test_depth_estimation():
    print("Testing Depth Estimation (MiDaS)...")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load MiDaS
    print("\nLoading MiDaS model...")
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.to(device)
    midas.eval()
    print("✓ MiDaS model loaded successfully")
    
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform
    
    # Load test image
    print("\nLoading test image...")
    if os.path.exists("outputs/test_image.png"):
        img = cv2.imread("outputs/test_image.png")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(img, (320, 240), 100, (255, 0, 0), -1)
        cv2.circle(img, (450, 150), 50, (0, 255, 0), -1)
        cv2.circle(img, (150, 350), 30, (0, 0, 255), -1)
    
    print(f"✓ Test image loaded: {img.shape}")
    
    # Run depth estimation
    print("\nRunning depth estimation...")
    input_batch = transform(img).to(device)
    
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    
    depth_map = prediction.cpu().numpy()
    print(f"✓ Depth map generated: {depth_map.shape}")
    print(f"  Depth range: [{depth_map.min():.2f}, {depth_map.max():.2f}]")
    
    # Normalize
    depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    
    # Visualize
    print("\nCreating visualization...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img)
    axes[0].set_title("Input Image")
    axes[0].axis('off')
    
    im1 = axes[1].imshow(depth_normalized, cmap='plasma')
    axes[1].set_title("Depth Map")
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    
    im2 = axes[2].imshow(1 - depth_normalized, cmap='gray')
    axes[2].set_title("Inverse Depth (Closer = Brighter)")
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    
    plt.tight_layout()
    plt.savefig("outputs/depth_test_result.png", dpi=150, bbox_inches='tight')
    print("✓ Visualization saved to outputs/depth_test_result.png")
    
    # Save depth
    np.save("outputs/test_depth_map.npy", depth_map)
    print("✓ Depth map saved to outputs/test_depth_map.npy")
    
    print("\n" + "="*60)
    print("DEPTH ESTIMATION TEST COMPLETE! ✓")
    print("="*60)

if __name__ == "__main__":
    test_depth_estimation()