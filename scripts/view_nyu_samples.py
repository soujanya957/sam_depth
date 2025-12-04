# scripts/view_nyu_samples.py
"""
View random samples from NYU Depth V2 dataset and save a grid image.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def view_samples(n_samples=5):
    print("Viewing NYU Depth V2 Samples...")

    data_dir = "data/nyu_depth_v2"
    img_dir = os.path.join(data_dir, "images")
    depth_dir = os.path.join(data_dir, "depth")
    labels_dir = os.path.join(data_dir, "labels")
    os.makedirs("outputs", exist_ok=True)

    # Ensure directories exist
    for p in [img_dir, depth_dir, labels_dir]:
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Missing directory: {p}. Run extract first.")

    # Gather all image indices
    images = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
    n_total = len(images)
    print(f"Total images: {n_total}")
    if n_total == 0:
        raise RuntimeError("No images found. Did extraction succeed?")

    # Sample indices
    indices = random.sample(range(n_total), min(n_samples, n_total))

    fig, axes = plt.subplots(len(indices), 3, figsize=(15, 5 * len(indices)))

    for i, idx in enumerate(indices):
        # Load RGB
        img = Image.open(os.path.join(img_dir, f"{idx:04d}.png"))

        # Load depth and normalize for display
        depth = np.load(os.path.join(depth_dir, f"{idx:04d}.npy"))
        depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        # Load labels
        labels = np.load(os.path.join(labels_dir, f"{idx:04d}.npy"))

        # Plot
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Sample {idx}: RGB")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(depth_norm, cmap='plasma')
        axes[i, 1].set_title("Depth")
        axes[i, 1].axis('off')

        axes[i, 2].imshow(labels, cmap='tab20')
        axes[i, 2].set_title(f"Segmentation ({len(np.unique(labels))} classes)")
        axes[i, 2].axis('off')

    plt.tight_layout()
    out_path = "outputs/nyu_samples.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {out_path}")

    # Print stats for the last sample
    print(f"\nDataset Statistics:")
    print(f"  Image shape: {np.array(img).shape}")
    print(f"  Depth shape: {depth.shape}")
    print(f"  Depth range: [{depth.min():.2f}, {depth.max():.2f}]")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Unique labels in sample: {len(np.unique(labels))}")

if __name__ == "__main__":
    view_samples(n_samples=5)
