"""
depth_encoder.py

Stable depth encoder with stride=16 overall and small refine blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthEncoder(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()

        # Build encoder with total stride 16
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )  # /2

        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )  # /4

        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )  # /8

        self.layer4 = nn.Sequential(
            nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )  # /16

        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, depth):
        """
        depth: (B,1,H,W)
        returns: (B, out_channels, H/16, W/16)
        """
        x = self.layer1(depth)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.refine(x)
        return x



# """
# Depth Encoder: Small CNN to process depth maps
# Matches SAM's image encoder output dimensions
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class DepthEncoder(nn.Module):
#     """
#     Lightweight CNN to encode depth maps into features
#     Output matches SAM's image encoder feature dimensions
#     """
    
#     def __init__(self, out_channels=256):
#         """
#         Args:
#             out_channels: Output feature channels (256 to match SAM ViT-B)
#         """
#         super().__init__()
        
#         # Encoder path - progressively downsample and increase channels
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True)
#         )  # 480x640 -> 240x320
        
#         self.conv2 = nn.Sequential(
#             nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True)
#         )  # 240x320 -> 120x160
        
#         self.conv3 = nn.Sequential(
#             nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True)
#         )  # 120x160 -> 60x80
        
#         self.conv4 = nn.Sequential(
#             nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True)
#         )  # 60x80 -> 30x40 (matches SAM's output for 480x640 input)
        
#         # Additional refinement layer
#         self.refine = nn.Sequential(
#             nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True)
#         )
        
#         self._init_weights()
    
#     def _init_weights(self):
#         """Initialize weights"""
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)
    
#     def forward(self, depth):
#         """
#         Args:
#             depth: (B, 1, H, W) depth maps
#         Returns:
#             features: (B, 256, H/16, W/16) depth features
#         """
#         x = self.conv1(depth)
#         x = self.conv2(x)
#         x = self.conv3(x)
#         x = self.conv4(x)
#         x = self.refine(x)
#         return x


# if __name__ == "__main__":
#     # Test the depth encoder
#     print("Testing Depth Encoder...")
    
#     model = DepthEncoder(out_channels=256)
    
#     # Count parameters
#     n_params = sum(p.numel() for p in model.parameters())
#     print(f"\nDepth Encoder parameters: {n_params:,}")
    
#     # Test forward pass
#     batch_size = 2
#     depth = torch.randn(batch_size, 1, 480, 640)
    
#     print(f"\nInput depth: {depth.shape}")
    
#     with torch.no_grad():
#         features = model(depth)
    
#     print(f"Output features: {features.shape}")
    
#     # Expected: (2, 256, 30, 40) for 480x640 input
#     expected_h = 480 // 16
#     expected_w = 640 // 16
    
#     if features.shape == (batch_size, 256, expected_h, expected_w):
#         print("\n✓ Depth Encoder working correctly!")
#     else:
#         print(f"\n✗ Expected shape: ({batch_size}, 256, {expected_h}, {expected_w})")
#         print(f"  Got: {features.shape}")