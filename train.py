"""
Main script for training a segmentation model.

This script handles the entire training process, including:
- Parsing command-line arguments for configuration.
- Setting up the model, data loaders, and optimizer.
- Running the training and validation loops.
- Saving the best model based on validation performance.
"""
import argparse
import copy
import logging
import time
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data import SegmentationDataset, get_train_augs, get_valid_augs
from model import UNet, SMPModel
from utils import setup_logging


def train_fn(
    data_loader: DataLoader, 
    model: torch.nn.Module, 
    optimizer: torch.optim.Optimizer, 
    device: torch.device
) -> float:
    """
    Performs one epoch of training.

    Args:
        data_loader: The DataLoader for the training set.
        model: The segmentation model to be trained.
        optimizer: The optimizer for updating model weights.
        device: The device (CPU or CUDA) to run training on.

    Returns:
        The average training loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    for images, masks in tqdm(data_loader, desc="Training"):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        _, loss = model(images, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(data_loader)

def eval_fn(
    data_loader: DataLoader, 
    model: torch.nn.Module, 
    device: torch.device
) -> Tuple[float, float, float]:
    """
    Performs one epoch of validation.

    Args:
        data_loader: The DataLoader for the validation set.
        model: The segmentation model to be evaluated.
        device: The device (CPU or CUDA) to run validation on.

    Returns:
        A tuple containing the average validation loss, IoU, and Dice score.
    """
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    
    with torch.no_grad():
        for images, masks in tqdm(data_loader, desc="Validation"):
            images = images.to(device)
            masks = masks.to(device)
    
            logits, loss = model(images, masks)
            pred_mask = torch.sigmoid(logits) > 0.5
            
            intersection = (pred_mask * masks).sum().item()
            union = (pred_mask.sum() + masks.sum()).item() - intersection
            
            iou = (intersection + 1e-7) / (union + 1e-7)
            total_iou += iou
            
            dice_score = (2 * intersection) / (pred_mask.sum().item() + masks.sum().item() + 1e-7)
            total_dice += dice_score
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(data_loader)
    avg_iou = total_iou / len(data_loader)
    avg_dice = total_dice / len(data_loader)
    
    return avg_loss, avg_iou, avg_dice

def get_data_loaders(
    train_csv_path: str, 
    valid_csv_path: str, 
    image_size: Tuple[int, int], 
    batch_size: int
) -> Tuple[DataLoader, DataLoader]:
    """
    Creates and returns the training and validation data loaders.

    Args:
        train_csv_path: Path to the training CSV file.
        valid_csv_path: Path to the validation CSV file.
        image_size: Target image dimensions.
        batch_size: The batch size for the data loaders.

    Returns:
        A tuple containing the training and validation data loaders.
    """
    traindf = pd.read_csv(train_csv_path)
    validdf = pd.read_csv(valid_csv_path)

    trainset = SegmentationDataset(traindf, get_train_augs(image_size), image_size)
    validset = SegmentationDataset(validdf, get_valid_augs(image_size), image_size)

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    validloader = DataLoader(validset, batch_size=batch_size)
    
    logging.info(f"Train dataset size: {len(trainset)}, Validation dataset size: {len(validset)}")
    return trainloader, validloader

def get_model(args: argparse.Namespace, device: torch.device) -> Tuple[torch.nn.Module, str]:
    """
    Initializes and returns the model and its save path based on arguments.

    Args:
        args: Command-line arguments.
        device: The device to move the model to.

    Returns:
        A tuple containing the initialized model and the path to save it.
    """
    if args.model_type == 'unet':
        model = UNet(n_channels=3, n_classes=1).to(device)
        model_save_path = 'unet.pt'
    else:
        model = SMPModel(
            architecture=args.architecture,
            encoder_name=args.encoder,
            encoder_weights=args.encoder_weights,
            in_channels=3,
            classes=1
        ).to(device)
        model_save_path = f'{args.architecture}_{args.encoder}.pt'
    
    logging.info(f"Using model: {model.__class__.__name__}")
    if args.model_type == 'smp':
        logging.info(f"Architecture: {args.architecture}, Encoder: {args.encoder}")
        
    return model, model_save_path

def main(args: argparse.Namespace):
    """
    Main function to run the training pipeline.

    Args:
        args: Command-line arguments.
    """
    setup_logging()
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {DEVICE}")
    
    IMAGE_SIZE = (args.image_size_h, args.image_size_w)
    train_csv = f'{args.base_path}/train.csv'
    valid_csv = f'{args.base_path}/valid.csv'

    trainloader, validloader = get_data_loaders(train_csv, valid_csv, IMAGE_SIZE, args.batch_size)
    model, model_save_path = get_model(args, DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_valid_loss = np.inf
    best_model_wts = None

    logging.info("--- Starting Training ---")
    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        
        train_loss = train_fn(trainloader, model, optimizer, DEVICE)
        valid_loss, valid_iou, valid_dice = eval_fn(validloader, model, DEVICE)
        
        epoch_duration = time.time() - epoch_start_time
        
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            logging.info(f"Epoch {epoch+1}: New best model found with validation loss: {valid_loss:.4f}")
        
        logging.info(
            f"Epoch: {epoch+1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Valid Loss: {valid_loss:.4f} | "
            f"Valid IoU: {valid_iou:.4f} | "
            f"Valid Dice: {valid_dice:.4f} | "
            f"Duration: {epoch_duration:.2f}s"
        )

    if best_model_wts:
        torch.save(best_model_wts, model_save_path)
        logging.info(f"Training finished. Best model saved to {model_save_path}")
    else:
        logging.warning("Training finished, but no best model was saved.")

def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a segmentation model.")
    parser.add_argument('--model_type', type=str, default='smp', choices=['unet', 'smp'], help="Type of model to use ('unet' or 'smp')")
    parser.add_argument('--architecture', type=str, default='Unet', help="Architecture for SMP model (e.g., 'Unet', 'FPN')")
    parser.add_argument('--encoder', type=str, default='efficientnet-b5', help="Encoder for SMP model")
    parser.add_argument('--encoder_weights', type=str, default='imagenet', help="Pretrained weights for the encoder")
    parser.add_argument('--epochs', type=int, default=50, help="Number of training epochs")
    parser.add_argument('--lr', type=float, default=0.00034, help="Learning rate")
    parser.add_argument('--base_path', type=str, default='/home/rojan/Documents/Flush', help="Base path for data files")
    parser.add_argument('--image_size_h', type=int, default=512, help="Image height")
    parser.add_argument('--image_size_w', type=int, default=128, help="Image width")
    parser.add_argument('--batch_size', type=int, default=10, help="Batch size")
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    main(args) 