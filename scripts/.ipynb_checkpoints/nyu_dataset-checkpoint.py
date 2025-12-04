"""
PyTorch Dataset for NYU Depth V2
Loads RGB, Depth, and Segmentation masks together
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random

class NYUDepthV2Dataset(Dataset):
    """NYU Depth V2 Dataset for SAM + Depth fusion"""
    
    def __init__(self, data_dir, split='train', transform=None, target_size=(480, 640)):
        """
        Args:
            data_dir: Path to nyu_depth_v2 folder
            split: 'train' or 'val'
            transform: Optional transforms
            target_size: (H, W) to resize images
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.target_size = target_size
        
        # Read split info
        split_file = os.path.join(data_dir, 'train_val_split.txt')
        with open(split_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith(split):
                    range_str = line.split(':')[1].strip()
                    start, end = map(int, range_str.split('-'))
                    self.indices = list(range(start, end + 1))
                    break
        
        print(f"{split.upper()} dataset: {len(self.indices)} samples")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        sample_idx = self.indices[idx]
        
        # Load RGB image
        img_path = os.path.join(self.data_dir, 'images', f'{sample_idx:04d}.png')
        image = Image.open(img_path).convert('RGB')
        
        # Load depth
        depth_path = os.path.join(self.data_dir, 'depth', f'{sample_idx:04d}.npy')
        depth = np.load(depth_path)
        
        # Load labels (segmentation)
        labels_path = os.path.join(self.data_dir, 'labels', f'{sample_idx:04d}.npy')
        labels = np.load(labels_path)
        
        # Convert to tensors
        image = TF.to_tensor(image)  # (3, H, W)
        depth = torch.from_numpy(depth).float().unsqueeze(0)  # (1, H, W)
        labels = torch.from_numpy(labels).long()  # (H, W)
        
        # Resize if needed
        if self.target_size != depth.shape[1:]:
            image = TF.resize(image, self.target_size)
            depth = TF.resize(depth, self.target_size)
            labels = TF.resize(labels.unsqueeze(0), self.target_size, 
                              interpolation=TF.InterpolationMode.NEAREST).squeeze(0)
        
        # Normalize depth (0-1 range)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        
        # Apply transforms if any
        if self.transform:
            image, depth, labels = self.transform(image, depth, labels)
        
        return {
            'image': image,           # (3, H, W)
            'depth': depth,           # (1, H, W)
            'labels': labels,         # (H, W)
            'sample_idx': sample_idx
        }


class RandomHorizontalFlip:
    """Random horizontal flip for all inputs"""
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, image, depth, labels):
        if random.random() < self.p:
            image = TF.hflip(image)
            depth = TF.hflip(depth)
            labels = TF.hflip(labels)
        return image, depth, labels


def get_dataloaders(data_dir, batch_size=4, num_workers=4):
    """Create train and val dataloaders"""
    
    # Define transforms
    train_transform = RandomHorizontalFlip(p=0.5)
    
    # Create datasets
    train_dataset = NYUDepthV2Dataset(
        data_dir=data_dir,
        split='train',
        transform=train_transform,
        target_size=(480, 640)
    )
    
    val_dataset = NYUDepthV2Dataset(
        data_dir=data_dir,
        split='val',
        transform=None,
        target_size=(480, 640)
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test the dataset
    print("Testing NYU Dataset...")
    
    train_loader, val_loader = get_dataloaders(
        data_dir='data/nyu_depth_v2',
        batch_size=2,
        num_workers=0
    )
    
    # Get one batch
    batch = next(iter(train_loader))
    
    print("\nBatch contents:")
    print(f"  Image: {batch['image'].shape} | {batch['image'].dtype}")
    print(f"  Depth: {batch['depth'].shape} | {batch['depth'].dtype}")
    print(f"  Labels: {batch['labels'].shape} | {batch['labels'].dtype}")
    print(f"  Sample indices: {batch['sample_idx']}")
    
    print("\nValue ranges:")
    print(f"  Image: [{batch['image'].min():.3f}, {batch['image'].max():.3f}]")
    print(f"  Depth: [{batch['depth'].min():.3f}, {batch['depth'].max():.3f}]")
    print(f"  Labels: [{batch['labels'].min()}, {batch['labels'].max()}]")
    
    print("\n✓ Dataset working correctly!")