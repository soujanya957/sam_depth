# scripts/extract_nyu_dataset.py
"""
Extract NYU Depth V2 labeled .mat into a folder structure:
data/nyu_depth_v2/
  images/*.png
  depth/*.npy and *_vis.png
  labels/*.npy
Also writes a simple train/val split.
"""

import os
import numpy as np
import h5py
from PIL import Image
from tqdm import tqdm

def extract_nyu_dataset():
    mat_path = "data/nyu_depth_v2/nyu_depth_v2_labeled.mat"
    output_dir = "data/nyu_depth_v2"
    os.makedirs(output_dir, exist_ok=True)

    dirs = {
        'images': os.path.join(output_dir, 'images'),
        'depth': os.path.join(output_dir, 'depth'),
        'labels': os.path.join(output_dir, 'labels'),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    print(f"Loading: {mat_path}")
    data = h5py.File(mat_path, 'r')

    # Shapes: images (N, 3, 640, 480), depths (N, 640, 480), labels (N, 640, 480)
    images = data['images']
    depths = data['depths']
    labels = data['labels']
    n_images = images.shape[0]
    print(f"Found {n_images} samples")

    for i in tqdm(range(n_images), desc="Extracting"):
        try:
            # Image: (C,H,W) -> (H,W,C) -> uint8
            img_chw = np.array(images[i])                 # (3,640,480)
            img_hwc = np.transpose(img_chw, (1, 2, 0))    # (640,480,3)

            if img_hwc.dtype != np.uint8:
                # Assume float in [0,1]; clamp and scale
                img_vis = np.clip(img_hwc, 0, 1)
                img_vis = (img_vis * 255).astype(np.uint8)
            else:
                img_vis = img_hwc

            Image.fromarray(img_vis, mode='RGB').save(os.path.join(dirs['images'], f'{i:04d}.png'))

            # Depth: (H,W) -> save raw .npy and normalized visualization
            depth = np.array(depths[i])                   # (640,480)
            np.save(os.path.join(dirs['depth'], f'{i:04d}.npy'), depth)

            depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
            depth_img = (depth_norm * 255).astype(np.uint8)
            Image.fromarray(depth_img, mode='L').save(os.path.join(dirs['depth'], f'{i:04d}_vis.png'))

            # Labels: (H,W) -> .npy
            label = np.array(labels[i])                   # (640,480)
            np.save(os.path.join(dirs['labels'], f'{i:04d}.npy'), label)

        except Exception as e:
            print(f"\nError processing image {i}: {e}")
            continue

    data.close()

    # Summary
    print("\n" + "="*60)
    print("EXTRACTION COMPLETE! ✓")
    print("="*60)
    print(f"\nDataset organized in: {output_dir}")
    print(f"  - images/: {n_images} RGB images (.png)")
    print(f"  - depth/: {n_images} depth maps (.npy + _vis.png)")
    print(f"  - labels/: {n_images} segmentation labels (.npy)")
    print(f"\nTotal: {n_images} samples")

    # Simple split
    train_split = int(0.8 * n_images)
    print(f"\nRecommended split:")
    print(f"  - Train: 0-{train_split-1} ({train_split} images)")
    print(f"  - Val: {train_split}-{n_images-1} ({n_images - train_split} images)")

    split_file = os.path.join(output_dir, 'train_val_split.txt')
    with open(split_file, 'w') as f:
        f.write(f"train: 0-{train_split-1}\n")
        f.write(f"val: {train_split}-{n_images-1}\n")
    print(f"\nSplit info saved to: {split_file}")

if __name__ == "__main__":
    extract_nyu_dataset()
