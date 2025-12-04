"""
Check Side-by-Side SAM vs SAM+Depth segmentation
"""

import sys
import os
sys.path.append(os.path.abspath("scripts"))

import os
import torch
import matplotlib.pyplot as plt

from nyu_dataset import get_dataloaders
from sam_depth_fusion import SAMDepthFusion  # your fusion model
from segment_anything import sam_model_registry, SamPredictor  # SAM library

# ------------------------------
# Settings
# ------------------------------
DATA_DIR = "data/nyu_depth_v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 2
NUM_WORKERS = 0
TARGET_SIZE = (480, 640)

# ------------------------------
# Load dataset
# ------------------------------
train_loader, val_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

# ------------------------------
# Load SAM + Depth model
# ------------------------------
# Path to your trained fusion model
FUSION_MODEL_PATH = "outputs/training_20251115_142520/best_model.pth"

sam_depth_model = SAMDepthFusion().to(DEVICE)
sam_depth_model.load_state_dict(torch.load(FUSION_MODEL_PATH, map_location=DEVICE))
sam_depth_model.eval()

# ------------------------------
# Load base SAM model for comparison
# ------------------------------
sam_checkpoint = "models/sam_vit_b_01ec64.pth"  # or whichever SAM model
sam_model = sam_model_registry["vit_b"](checkpoint=sam_checkpoint).to(DEVICE)
sam_predictor = SamPredictor(sam_model)

# ------------------------------
# Visualization function
# ------------------------------
def show_side_by_side(image, sam_mask, fusion_mask, sample_idx):
    """
    image: (3,H,W) tensor
    sam_mask: (H,W) numpy
    fusion_mask: (H,W) numpy
    """
    image_np = image.permute(1, 2, 0).cpu().numpy()
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(image_np)
    plt.title(f"RGB Image\nSample {sample_idx}")
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.imshow(image_np)
    plt.imshow(sam_mask, alpha=0.5, cmap="jet")
    plt.title("SAM Only")
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.imshow(image_np)
    plt.imshow(fusion_mask, alpha=0.5, cmap="jet")
    plt.title("SAM + Depth")
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()

# ------------------------------
# Run side-by-side check on one batch
# ------------------------------
batch = next(iter(val_loader))

images = batch['image'].to(DEVICE)  # (B,3,H,W)
depths = batch['depth'].to(DEVICE)  # (B,1,H,W)
sample_indices = batch['sample_idx']

with torch.no_grad():
    for i in range(images.shape[0]):
        image = images[i]
        depth = depths[i]
        idx = sample_indices[i].item()
        
        # SAM prediction (use the center point of the image as a prompt)
        H, W = image.shape[1:]
        sam_predictor.set_image(image.cpu().numpy().transpose(1,2,0))
        input_point = torch.tensor([[H//2, W//2]])  # single center point
        input_label = torch.tensor([1])
        sam_masks, _, _ = sam_predictor.predict(
            point_coords=input_point.unsqueeze(0).numpy(),
            point_labels=input_label.unsqueeze(0).numpy(),
            multimask_output=False
        )
        sam_mask = sam_masks[0]
        
        # SAM + Depth prediction
        fusion_mask = sam_depth_model.predict(image.unsqueeze(0), depth.unsqueeze(0))[0]  # assuming your model has predict()
        
        # Show side-by-side
        show_side_by_side(image, sam_mask, fusion_mask, idx)
