"""
sam_depth_fusion.py

SAM + Depth fusion with gated feature fusion and prompt-aware mask decoding.
Designed to avoid trivial "depth cheating" while still leveraging geometry.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry

from depth_encoder import DepthEncoder


class SAMDepthFusion(nn.Module):
    def __init__(self, sam_checkpoint, model_type='vit_b', freeze_sam=True, img_size=1024, gate_init=0.0):
        """
        Args:
            sam_checkpoint: path to SAM checkpoint
            model_type: 'vit_b' etc.
            freeze_sam: whether to freeze SAM image encoder & prompt encoder
            img_size: SAM canonical input size
            gate_init: initial gate value (logit) for depth contribution (0 -> 0.5 after sigmoid)
        """
        super().__init__()
        self.img_size = img_size

        # Load SAM
        self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)

        # Freeze SAM encoders optionally (you can fine-tune later)
        self.freeze_sam = freeze_sam
        if freeze_sam:
            for p in self.sam.image_encoder.parameters():
                p.requires_grad = False
            for p in self.sam.prompt_encoder.parameters():
                p.requires_grad = False
            # DECODER we keep trainable (if desired) to adapt to fused features
            print("SAM encoders frozen; prompt_encoder frozen; mask_decoder trainable")

        # Depth encoder outputs 256 channels (matching SAM ViT-B)
        self.depth_encoder = DepthEncoder(out_channels=256)

        # 1x1 conv to align channels and fuse
        self.fuse_conv = nn.Conv2d(512, 256, kernel_size=1)
        self.fuse_bn = nn.BatchNorm2d(256)
        self.act = nn.ReLU(inplace=True)

        # Learnable gate: controls depth contribution (scalar per channel could be used)
        # gate is a sigmoid(logit) applied to depth_features before concatenation (or to fused)
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))

        # small dropout to discourage trivial overfit to depth
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, image, depth):
        """
        Args:
            image: (B,3,H,W) floats [0..1] ideally
            depth: (B,1,H,W) floats (raw depth)
        Returns:
            fused_features: (B,256,H_sam,W_sam)
            orig_size: (H, W)
        """
        B, _, H, W = image.shape
        orig_size = (H, W)

        # Normalize depth per-sample to zero mean unit var (prevents trivial scale leaks)
        # Add small eps to avoid division by zero
        depth = depth.clone()
        depth_mean = depth.flatten(1).mean(dim=1).view(B, 1, 1, 1)
        depth_std = depth.flatten(1).std(dim=1).view(B, 1, 1, 1).clamp_min(1e-6)
        depth = (depth - depth_mean) / depth_std

        # Resize to SAM canonical size
        if (H, W) != (self.img_size, self.img_size):
            image_resized = F.interpolate(image, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
            depth_resized = F.interpolate(depth, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        else:
            image_resized = image
            depth_resized = depth

        # SAM image encoder -> returns (B, 256, H_sam, W_sam)
        if self.freeze_sam:
            with torch.no_grad():
                rgb_features = self.sam.image_encoder(image_resized)
        else:
            rgb_features = self.sam.image_encoder(image_resized)

        # Depth encoder
        depth_feat = self.depth_encoder(depth_resized)  # (B,256, h_d, w_d)
        # Ensure exact spatial match
        depth_feat = F.interpolate(depth_feat, size=rgb_features.shape[2:], mode='bilinear', align_corners=False)

        # Gated fusion - compute gate scalar [0,1]
        gate = torch.sigmoid(self.gate_logit)  # scalar in (0..1)
        # Option A: gate depth before concatenation
        gated_depth = depth_feat * gate

        # Concatenate and fuse
        concat = torch.cat([rgb_features, gated_depth], dim=1)  # (B,512,Hs,Ws)
        fused = self.fuse_conv(concat)
        fused = self.fuse_bn(fused)
        fused = self.act(fused)
        fused = self.dropout(fused)

        return fused, orig_size

    def predict_masks(self, image, depth, point_coords=None, point_labels=None, boxes=None,
                      multimask_output=True, return_logits=False):
        """
        Predict masks using SAM mask decoder on fused features.
        Returns masks (B, K, H_orig, W_orig) (if return_logits False -> boolean mask), and iou_preds (B, K)
        Note: point_coords expected in original pixel coordinates (B, N, 2)
        """
        fused_features, orig_size = self.forward(image, depth)
        B = fused_features.shape[0]

        # Scale prompts from original -> SAM input
        # orig_size is same for the batch (we assume consistent dataset resizing)
        H_orig, W_orig = orig_size
        scale_x = self.img_size / W_orig
        scale_y = self.img_size / H_orig

        if point_coords is not None:
            # expect tensor (B, N, 2)
            pc = point_coords.clone().float()
            pc[..., 0] = pc[..., 0] * scale_x
            pc[..., 1] = pc[..., 1] * scale_y
        else:
            pc = None

        if boxes is not None:
            bx = boxes.clone().float()
            bx[..., [0, 2]] *= scale_x
            bx[..., [1, 3]] *= scale_y
        else:
            bx = None

        # Run per-sample because SAM decoder is designed for single-sample prompt decoding
        masks_low = []
        iou_preds = []
        for i in range(B):
            feat = fused_features[i:i+1]  # (1,256,Hs,Ws)
            pts_i = pc[i:i+1] if pc is not None else None
            labels_i = point_labels[i:i+1] if point_labels is not None else None
            boxes_i = bx[i:i+1] if bx is not None else None

            sparse_emb, dense_emb = self.sam.prompt_encoder(
                points=(pts_i, labels_i) if pts_i is not None else None,
                boxes=boxes_i,
                masks=None,
            )

            # get image_pe from prompt_encoder (dense positional encoding)
            image_pe = self.sam.prompt_encoder.get_dense_pe()

            low_res_mask_logits, iou_pred = self.sam.mask_decoder(
                image_embeddings=feat,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=multimask_output
            )
            masks_low.append(low_res_mask_logits)
            iou_preds.append(iou_pred)

        masks_low = torch.cat(masks_low, dim=0)  # (B, K, Hs, Ws) or (B, 1, Hs, Ws)
        iou_preds = torch.cat(iou_preds, dim=0)  # (B, K)

        # Upsample masks to orig size
        masks_up = F.interpolate(masks_low, size=orig_size, mode='bilinear', align_corners=False)

        if not return_logits:
            masks_up = masks_up > getattr(self.sam, "mask_threshold", 0.0)

        return masks_up, iou_preds





# """
# SAM + Depth Fusion Model
# Integrates depth features with SAM for improved segmentation
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from segment_anything import sam_model_registry
# from depth_encoder import DepthEncoder

# class SAMDepthFusion(nn.Module):
#     """
#     SAM with Depth Fusion (Option B: Feature-level fusion)
#     """
    
#     def __init__(self, sam_checkpoint, model_type='vit_b', freeze_sam=True, img_size=1024):
#         """
#         Args:
#             sam_checkpoint: Path to SAM checkpoint
#             model_type: 'vit_b', 'vit_l', or 'vit_h'
#             freeze_sam: If True, freeze SAM weights (only train depth encoder + fusion)
#             img_size: SAM input size (default 1024)
#         """
#         super().__init__()
        
#         self.img_size = img_size
        
#         # Load SAM
#         self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        
#         # Freeze SAM if requested
#         self.freeze_sam_weights = freeze_sam
#         if freeze_sam:
#             for param in self.sam.parameters():
#                 param.requires_grad = False
#             print("SAM weights frozen - only training depth encoder + fusion")
#         else:
#             print("SAM weights trainable")
        
#         # Depth encoder (outputs same resolution as SAM encoder)
#         self.depth_encoder = DepthEncoder(out_channels=256)
        
#         # Fusion layer: concatenate RGB + Depth features (512 -> 256)
#         self.fusion = nn.Sequential(
#             nn.Conv2d(512, 256, kernel_size=1),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True)
#         )
    
#     def forward(self, image, depth):
#         """
#         Args:
#             image: (B, 3, H, W) RGB images
#             depth: (B, 1, H, W) depth maps
#         Returns:
#             Fused image embeddings that can be used with SAM's mask decoder
#         """
#         # Resize to SAM's expected input size
#         orig_size = image.shape[2:]
#         if orig_size != (self.img_size, self.img_size):
#             image_resized = F.interpolate(image, size=(self.img_size, self.img_size), 
#                                          mode='bilinear', align_corners=False)
#             depth_resized = F.interpolate(depth, size=(self.img_size, self.img_size),
#                                          mode='bilinear', align_corners=False)
#         else:
#             image_resized = image
#             depth_resized = depth
        
#         # Get SAM image features
#         if self.freeze_sam_weights:
#             with torch.no_grad():
#                 rgb_features = self.sam.image_encoder(image_resized)  # (B, 256, 64, 64)
#         else:
#             rgb_features = self.sam.image_encoder(image_resized)
        
#         # Get depth features - need to match SAM's output size
#         depth_features_raw = self.depth_encoder(depth_resized)  # (B, 256, H/16, W/16)
        
#         # Resize depth features to match SAM encoder output (64x64 for 1024 input)
#         sam_feat_size = rgb_features.shape[2:]
#         if depth_features_raw.shape[2:] != sam_feat_size:
#             depth_features = F.interpolate(depth_features_raw, size=sam_feat_size,
#                                           mode='bilinear', align_corners=False)
#         else:
#             depth_features = depth_features_raw
        
#         # Fuse features
#         concatenated = torch.cat([rgb_features, depth_features], dim=1)  # (B, 512, 64, 64)
#         fused_features = self.fusion(concatenated)  # (B, 256, 64, 64)
        
#         return fused_features, orig_size
    
#     def predict_masks(self, image, depth, point_coords=None, point_labels=None, boxes=None, 
#                      multimask_output=True, return_logits=False):
#         """
#         Generate masks using fused features
        
#         Args:
#             image: (B, 3, H, W) RGB images
#             depth: (B, 1, H, W) depth maps
#             point_coords: (B, N, 2) point prompts in original image coordinates
#             point_labels: (B, N) point labels (1=foreground, 0=background)
#             boxes: (B, 4) box prompts [x1, y1, x2, y2] in original coordinates
#             multimask_output: If True, output 3 masks
#             return_logits: If True, return mask logits instead of binary masks
#         Returns:
#             masks: Predicted segmentation masks in original resolution
#             iou_predictions: Predicted IoU scores
#         """
#         # Get fused features
#         fused_features, orig_size = self.forward(image, depth)
        
#         batch_size = image.shape[0]
        
#         # Scale prompts to SAM's input size
#         if point_coords is not None:
#             scale_x = self.img_size / orig_size[1]
#             scale_y = self.img_size / orig_size[0]
#             point_coords_scaled = point_coords.clone()
#             point_coords_scaled[..., 0] *= scale_x
#             point_coords_scaled[..., 1] *= scale_y
#         else:
#             point_coords_scaled = None
        
#         if boxes is not None:
#             scale_x = self.img_size / orig_size[1]
#             scale_y = self.img_size / orig_size[0]
#             boxes_scaled = boxes.clone()
#             boxes_scaled[..., [0, 2]] *= scale_x
#             boxes_scaled[..., [1, 3]] *= scale_y
#         else:
#             boxes_scaled = None
        
#         # Process each sample in the batch separately (SAM's decoder expects single samples)
#         all_masks = []
#         all_iou_pred = []
        
#         for i in range(batch_size):
#             # Get features for this sample
#             feat = fused_features[i:i+1]  # (1, 256, 64, 64)
            
#             # Get prompts for this sample
#             pts = point_coords_scaled[i:i+1] if point_coords_scaled is not None else None
#             pt_labels = point_labels[i:i+1] if point_labels is not None else None
#             bxs = boxes_scaled[i:i+1] if boxes_scaled is not None else None
            
#             # Prepare prompts for SAM's mask decoder
#             sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
#                 points=(pts, pt_labels) if pts is not None else None,
#                 boxes=bxs,
#                 masks=None,
#             )
            
#             # Generate masks using SAM's decoder with fused features
#             low_res_masks, iou_predictions = self.sam.mask_decoder(
#                 image_embeddings=feat,
#                 image_pe=self.sam.prompt_encoder.get_dense_pe(),
#                 sparse_prompt_embeddings=sparse_embeddings,
#                 dense_prompt_embeddings=dense_embeddings,
#                 multimask_output=multimask_output,
#             )
            
#             all_masks.append(low_res_masks)
#             all_iou_pred.append(iou_predictions)
        
#         # Concatenate results
#         low_res_masks = torch.cat(all_masks, dim=0)
#         iou_predictions = torch.cat(all_iou_pred, dim=0)
        
#         # Upscale masks to original resolution
#         masks = F.interpolate(
#             low_res_masks,
#             size=orig_size,
#             mode='bilinear',
#             align_corners=False
#         )
        
#         if not return_logits:
#             masks = masks > self.sam.mask_threshold
        
#         return masks, iou_predictions


# if __name__ == "__main__":
#     # Test the fusion model
#     print("Testing SAM + Depth Fusion Model...")
    
#     model = SAMDepthFusion(
#         sam_checkpoint='models/sam_vit_b_01ec64.pth',
#         model_type='vit_b',
#         freeze_sam=True
#     )
    
#     # Move to GPU if available
#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     model = model.to(device)
#     print(f"Device: {device}")
    
#     # Count trainable parameters
#     trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     total = sum(p.numel() for p in model.parameters())
    
#     print(f"\nParameters:")
#     print(f"  Total: {total:,}")
#     print(f"  Trainable: {trainable:,} ({100*trainable/total:.1f}%)")
    
#     # Test forward pass
#     batch_size = 2
#     image = torch.randn(batch_size, 3, 480, 640).to(device)
#     depth = torch.randn(batch_size, 1, 480, 640).to(device)
    
#     print(f"\nInput shapes:")
#     print(f"  Image: {image.shape}")
#     print(f"  Depth: {depth.shape}")
    
#     with torch.no_grad():
#         fused_features, orig_size = model(image, depth)
    
#     print(f"\nOutput:")
#     print(f"  Fused features: {fused_features.shape}")
#     print(f"  Original size: {orig_size}")
    
#     # Test mask prediction
#     print("\nTesting mask prediction...")
#     point_coords = torch.tensor([[[320, 240]], [[400, 300]]]).float().to(device)  # Center points
#     point_labels = torch.tensor([[1], [1]]).to(device)  # Foreground
    
#     with torch.no_grad():
#         masks, iou_pred = model.predict_masks(image, depth, point_coords, point_labels)
    
#     print(f"  Masks: {masks.shape}")
#     print(f"  IoU predictions: {iou_pred.shape}")
    
#     print("\n✓ SAM + Depth Fusion model working correctly!")