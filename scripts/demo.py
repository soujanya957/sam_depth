"""
Interactive demo for SAM + Depth Fusion
Click on images to segment objects
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import sys
sys.path.append('scripts')
from nyu_dataset import NYUDepthV2Dataset
from sam_depth_fusion import SAMDepthFusion


class InteractiveDemo:
    def __init__(self, model, dataset, device):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.current_idx = 0
        self.points = []
        self.labels = []
        
        # Create figure
        self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 10))
        self.fig.suptitle('SAM + Depth Interactive Demo\nLeft click: Foreground | Right click: Background | Space: Next image', 
                         fontsize=14)
        
        # Flatten axes for easier indexing
        self.axes = self.axes.flatten()
        
        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # Add buttons
        ax_next = plt.axes([0.81, 0.05, 0.1, 0.04])
        ax_clear = plt.axes([0.7, 0.05, 0.1, 0.04])
        self.btn_next = Button(ax_next, 'Next')
        self.btn_clear = Button(ax_clear, 'Clear')
        self.btn_next.on_clicked(self.next_image)
        self.btn_clear.on_clicked(self.clear_points)
        
        # Load first image
        self.load_image()
    
    def load_image(self):
        """Load current image"""
        sample = self.dataset[self.current_idx]
        
        self.image = sample['image']
        self.depth = sample['depth']
        self.labels = []
        self.points = []
        
        self.image_np = self.image.numpy().transpose(1, 2, 0)
        self.depth_np = self.depth[0].numpy()
        
        self.update_display()
    
    def update_display(self):
        """Update all subplots"""
        for ax in self.axes:
            ax.clear()
        
        # Original RGB
        self.axes[0].imshow(self.image_np)
        self.axes[0].set_title('RGB Image (Click to segment)')
        self.axes[0].axis('off')
        
        # Plot points
        if self.points:
            pts = np.array(self.points)
            labels = np.array(self.labels)
            fg_pts = pts[labels == 1]
            bg_pts = pts[labels == 0]
            
            if len(fg_pts) > 0:
                self.axes[0].scatter(fg_pts[:, 0], fg_pts[:, 1], 
                                    c='lime', s=100, marker='*', 
                                    edgecolors='black', linewidths=1)
            if len(bg_pts) > 0:
                self.axes[0].scatter(bg_pts[:, 0], bg_pts[:, 1], 
                                    c='red', s=100, marker='x',
                                    linewidths=2)
        
        # Depth map
        self.axes[1].imshow(self.depth_np, cmap='plasma')
        self.axes[1].set_title('Depth Map')
        self.axes[1].axis('off')
        
        # Ground truth
        gt_mask = self.dataset[self.current_idx]['labels'] > 0
        self.axes[2].imshow(self.image_np)
        self.axes[2].imshow(gt_mask, alpha=0.5, cmap='Reds')
        self.axes[2].set_title('Ground Truth')
        self.axes[2].axis('off')
        
        # Generate predictions if we have points
        if self.points:
            self.generate_prediction()
        else:
            # Empty placeholders
            for i in range(3, 6):
                self.axes[i].text(0.5, 0.5, 'Click on image\nto segment', 
                                 ha='center', va='center', fontsize=12)
                self.axes[i].axis('off')
        
        plt.draw()
    
    def generate_prediction(self):
        """Generate and display prediction"""
        # Prepare inputs
        image_t = self.image.unsqueeze(0).to(self.device)
        depth_t = self.depth.unsqueeze(0).to(self.device)
        
        points_t = torch.tensor([self.points]).float().to(self.device)
        labels_t = torch.tensor([self.labels]).to(self.device)
        
        # Predict
        with torch.no_grad():
            masks, iou_pred = self.model.predict_masks(
                image_t, depth_t, points_t, labels_t,
                multimask_output=True, return_logits=False
            )
        
        # Show three predictions
        for i in range(3):
            self.axes[3+i].imshow(self.image_np)
            self.axes[3+i].imshow(masks[0, i].cpu().numpy(), 
                                 alpha=0.5, cmap='Greens')
            self.axes[3+i].set_title(f'Prediction {i+1}\n(IoU: {iou_pred[0, i]:.3f})')
            self.axes[3+i].axis('off')
    
    def on_click(self, event):
        """Handle mouse clicks"""
        if event.inaxes == self.axes[0]:
            x, y = int(event.xdata), int(event.ydata)
            
            # Left click = foreground, right click = background
            if event.button == 1:  # Left click
                label = 1
            elif event.button == 3:  # Right click
                label = 0
            else:
                return
            
            self.points.append([x, y])
            self.labels.append(label)
            
            self.update_display()
    
    def on_key(self, event):
        """Handle keyboard"""
        if event.key == ' ':  # Space bar
            self.next_image(None)
        elif event.key == 'c':  # C key
            self.clear_points(None)
    
    def next_image(self, event):
        """Load next image"""
        self.current_idx = (self.current_idx + 1) % len(self.dataset)
        self.load_image()
    
    def clear_points(self, event):
        """Clear all points"""
        self.points = []
        self.labels = []
        self.update_display()
    
    def show(self):
        """Show the demo"""
        plt.show()


def main():
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load dataset
    print("Loading validation dataset...")
    val_dataset = NYUDepthV2Dataset(
        data_dir='data/nyu_depth_v2',
        split='val',
        transform=None,
        target_size=(480, 640)
    )
    
    # Load trained model
    print("Loading trained model...")
    model = SAMDepthFusion(
        sam_checkpoint='models/sam_vit_b_01ec64.pth',
        model_type='vit_b',
        freeze_sam=True
    )
    
    # Find checkpoint
    training_dirs = sorted([d for d in os.listdir('outputs') 
                           if d.startswith('training_')])
    if training_dirs:
        latest_training = os.path.join('outputs', training_dirs[-1])
        checkpoint_path = os.path.join(latest_training, 'best_model.pth')
        
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(latest_training, 'latest_model.pth')
        
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    model.eval()
    
    # Launch demo
    print("\nLaunching interactive demo...")
    print("Instructions:")
    print("  - Left click: Mark foreground point")
    print("  - Right click: Mark background point")
    print("  - Space/Next button: Load next image")
    print("  - C/Clear button: Clear all points")
    
    demo = InteractiveDemo(model, val_dataset, device)
    demo.show()


if __name__ == "__main__":
    main()