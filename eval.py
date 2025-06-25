"""
Script for evaluating a trained segmentation model.

This script loads a trained model and evaluates its performance on the
test set, reporting key metrics like loss, pixel accuracy, Dice score, and IoU.
"""
import argparse
import logging
from typing import Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SegmentationDataset, get_valid_augs
from model import UNet, SMPModel
from utils import setup_logging


def eval_model(
    data_loader: DataLoader, 
    model: torch.nn.Module, 
    device: torch.device
) -> Tuple[float, float, float, float]:
    """
    Evaluates the model on a given dataset.

    Args:
        data_loader: The DataLoader for the evaluation set.
        model: The trained model to evaluate.
        device: The device (CPU or CUDA) to run evaluation on.

    Returns:
        A tuple containing mean loss, pixel accuracy, mean Dice score, and mean IoU.
    """
    model.eval()
    num_correct = 0
    num_pixels = 0
    total_dice = 0.0
    total_loss = 0.0
    total_iou = 0.0
    
    with torch.no_grad():
        for images, masks in tqdm(data_loader, "Evaluating"):
            images = images.to(device)
            masks = masks.to(device)
    
            logits, loss = model(images, masks)
            pred_mask = torch.sigmoid(logits) > 0.5
            
            num_correct += (pred_mask == masks).sum().item()
            num_pixels += torch.numel(pred_mask)
            
            intersection = (pred_mask * masks).sum().item()
            union = (pred_mask.sum() + masks.sum()).item() - intersection
            
            iou = (intersection + 1e-7) / (union + 1e-7)
            total_iou += iou
            
            dice_score = (2 * intersection) / (pred_mask.sum().item() + masks.sum().item() + 1e-7)
            total_dice += dice_score
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(data_loader)
    pixel_accuracy = (num_correct / num_pixels) * 100
    avg_dice = total_dice / len(data_loader)
    avg_iou = total_iou / len(data_loader)
    
    return avg_loss, pixel_accuracy, avg_dice, avg_iou

def main(args: argparse.Namespace):
    """
    Main function to run the evaluation pipeline.

    Args:
        args: Command-line arguments.
    """
    setup_logging()

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {DEVICE}")

    IMAGE_SIZE = (args.image_size_h, args.image_size_w)
    test_csv = f'{args.base_path}/test.csv'

    # --- Load Model ---
    if args.model_type == 'unet':
        model_path = 'unet.pt'
        model = UNet(n_channels=3, n_classes=1)
    else:
        model_path = f'{args.architecture}_{args.encoder}.pt'
        model = SMPModel(
            architecture=args.architecture,
            encoder_name=args.encoder,
            encoder_weights=None,  # Not needed for inference
            in_channels=3,
            classes=1
        )
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE)
        logging.info(f"Model loaded successfully from {model_path}")
    except FileNotFoundError:
        logging.error(f"Model file not found at {model_path}. Please ensure the model is trained and the path is correct.")
        return

    # --- Load Data ---
    testdf = pd.read_csv(test_csv)
    testset = SegmentationDataset(testdf, get_valid_augs(IMAGE_SIZE), IMAGE_SIZE)
    testloader = DataLoader(testset, batch_size=args.batch_size)
    logging.info(f"Test dataset size: {len(testset)}")

    # --- Evaluate ---
    mean_loss, pixel_accuracy, mean_dice, mean_iou = eval_model(testloader, model, DEVICE)

    logging.info("--- Evaluation Results ---")
    logging.info(f"Mean Loss: {mean_loss:.4f}")
    logging.info(f"Pixel Accuracy: {pixel_accuracy:.2f}%")
    logging.info(f"Mean Dice Score: {mean_dice:.4f}")
    logging.info(f"Mean IoU: {mean_iou:.4f}")

def parse_args() -> argparse.Namespace:
    """Parses command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a segmentation model.")
    parser.add_argument('--model_type', type=str, default='smp', choices=['unet', 'smp'], help="Type of model used for training.")
    parser.add_argument('--architecture', type=str, default='Unet', help="Architecture for SMP model.")
    parser.add_argument('--encoder', type=str, default='efficientnet-b5', help="Encoder for SMP model.")
    parser.add_argument('--base_path', type=str, default='/home/rojan/Documents/Flush', help="Base path for data files.")
    parser.add_argument('--image_size_h', type=int, default=512, help="Image height used during training.")
    parser.add_argument('--image_size_w', type=int, default=128, help="Image width used during training.")
    parser.add_argument('--batch_size', type=int, default=10, help="Batch size for evaluation.")
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    main(args) 