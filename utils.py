"""
Utility functions for the segmentation project, including logging and visualization.
"""
import logging
import os
import sys
from typing import List, Tuple, Any

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset

def setup_logging(log_level: str = 'INFO') -> None:
    """
    Configures the root logger for the project.

    This function sets up a logger that streams to stdout, using a format
    that includes the timestamp, log level, and message.

    Args:
        log_level: The minimum level of logs to display (e.g., 'DEBUG', 'INFO').
    """
    log_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(log_format)
    
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # Avoid adding duplicate handlers if this function is called multiple times
    if not logger.handlers:
        logger.addHandler(handler)

def visualize_sample(
    dataset: Dataset, 
    idx: int, 
    num_samples: int = 5, 
    figsize: Tuple[int, int] = (20, 8)
) -> None:
    """
    Visualizes an original sample and several augmented versions from a dataset.

    Args:
        dataset: The dataset to draw samples from.
        idx: The index of the original sample to visualize.
        num_samples: The total number of samples to display (1 original + n-1 augmented).
        figsize: The size of the matplotlib figure.
    """
    fig, axs = plt.subplots(2, num_samples, figsize=figsize)
    
    # Get the original image and mask
    orig_img, orig_mask = dataset[idx]
    
    # Convert torch tensor to numpy for visualization
    orig_img_np = orig_img.numpy().transpose(1, 2, 0)
    orig_mask_np = orig_mask.numpy().squeeze()
    
    # Display original image and mask
    axs[0, 0].imshow(orig_img_np)
    axs[0, 0].set_title("Original Image")
    axs[1, 0].imshow(orig_mask_np, cmap='gray')
    axs[1, 0].set_title("Original Mask")
    
    # Generate and display augmented samples
    for i in range(1, num_samples):
        img, mask = dataset[idx]
        
        # Convert torch tensor to numpy for visualization
        img_np = img.numpy().transpose(1, 2, 0)
        mask_np = mask.numpy().squeeze()
        
        axs[0, i].imshow(img_np)
        axs[0, i].set_title(f"Augmented Image {i}")
        axs[1, i].imshow(mask_np, cmap='gray')
        axs[1, i].set_title(f"Augmented Mask {i}")
    
    for ax in axs.flatten():
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()


def show_image_trio(
    raw_image: torch.Tensor, 
    gt_mask: torch.Tensor, 
    pred_mask: torch.Tensor, 
    image_path: str, 
    index: int, 
    predictions_dir: str
) -> None:
    """
    Displays and saves a comparison of a raw image, ground truth mask, and predicted mask.

    Args:
        raw_image: The raw input image tensor.
        gt_mask: The ground truth mask tensor.
        pred_mask: The predicted mask tensor.
        image_path: The path to the original image file.
        index: The index of the image, used for the output filename.
        predictions_dir: The directory where the analysis image will be saved.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle(f"Image {index}: {image_path}", fontsize=16)

    ax1.set_title('Raw Image')
    ax1.imshow(raw_image.squeeze().cpu().permute(1, 2, 0))
    ax1.axis('off')

    ax2.set_title('Ground Truth Mask')
    ax2.imshow(gt_mask.squeeze().cpu(), cmap='gray')
    ax2.axis('off')

    ax3.set_title('Prediction')
    ax3.imshow(pred_mask.squeeze().cpu(), cmap='gray')
    ax3.axis('off')

    plt.tight_layout()
    save_path = os.path.join(predictions_dir, f'analysis_image_{index}.png')
    plt.savefig(save_path)
    plt.close()

    logging.info(f"Image {index}: Analysis saved to {save_path}") 