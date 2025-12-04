# scripts/debug_nyu_format.py
"""
Debug NYU dataset format and visualize shapes correctly.
"""

import numpy as np
import h5py
import matplotlib.pyplot as plt
import os

# Load the .mat file
data = h5py.File("data/nyu_depth_v2/nyu_depth_v2_labeled.mat", 'r')

print("Dataset keys:", list(data.keys()))
print("\nShapes:")
print(f"images: {data['images'].shape}")   # (N, 3, 640, 480) = (N, C, H, W)
print(f"depths: {data['depths'].shape}")   # (N, 640, 480) = (N, H, W)
print(f"labels: {data['labels'].shape}")   # (N, 640, 480) = (N, H, W)

# Extract first sample
img_chw = np.array(data['images'][0])      # (3, 640, 480)
depth_hw = np.array(data['depths'][0])     # (640, 480)
labels_hw = np.array(data['labels'][0])    # (640, 480)

# Transpose image to (H, W, C) for matplotlib
img_hwc = np.transpose(img_chw, (1, 2, 0))  # (640, 480, 3)

# Optionally convert to uint8 if in [0, 1]
if img_hwc.dtype != np.uint8:
    img_vis = np.clip(img_hwc, 0, 1)
    img_vis = (img_vis * 255).astype(np.uint8)
else:
    img_vis = img_hwc

# Normalize depth for visualization
depth_norm = (depth_hw - depth_hw.min()) / (depth_hw.max() - depth_hw.min() + 1e-8)

# Make output dir
os.makedirs("outputs", exist_ok=True)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_vis)
axes[0].set_title(f"RGB (HWC): {img_vis.shape}")
axes[0].axis('off')

axes[1].imshow(depth_norm, cmap='plasma')
axes[1].set_title(f"Depth (HW): {depth_hw.shape}")
axes[1].axis('off')

axes[2].imshow(labels_hw, cmap='tab20')
axes[2].set_title(f"Labels (HW): {labels_hw.shape} | classes: {len(np.unique(labels_hw))}")
axes[2].axis('off')

plt.tight_layout()
plt.savefig("outputs/debug_nyu_format.png", dpi=150, bbox_inches='tight')
print("\n✓ Saved debug visualization to outputs/debug_nyu_format.png")

data.close()
