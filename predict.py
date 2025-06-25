"""
Script for running inference with a trained segmentation model.

This script can be used to:
1.  Generate and save analysis images that compare raw images, ground truth
    masks, and predicted masks.
2.  Generate and save predicted masks resized to their original image dimensions.
"""
import argparse
import logging
import os
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SegmentationDataset, get_valid_augs
from model import UNet, SMPModel
from utils import setup_logging, show_image_trio


def get_model(args: argparse.Namespace, device: torch.device) -> Tuple[torch.nn.Module, str]:
    """
    Loads a trained model based on command-line arguments.

    Args:
        args: The command-line arguments.
        device: The device to load the model onto.

    Returns:
        A tuple containing the loaded model and the path it was loaded from.
    """
    if args.model_type == 'unet':
        model_path = 'unet.pt'
        model = UNet(n_channels=3, n_classes=1)
    else:
        model_path = f'{args.architecture}_{args.encoder}.pt'
        model = SMPModel(
            architecture=args.architecture,
            encoder_name=args.encoder,
            encoder_weights=None,
            in_channels=3,
            classes=1
        )
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        logging.info(f"Loaded model from {model_path}")
    except FileNotFoundError:
        logging.error(f"Model file not found at {model_path}. Cannot proceed with prediction.")
        sys.exit(1)
        
    return model.to(device).eval(), model_path

def predict_and_visualize(args: argparse.Namespace, device: torch.device):
    """
    Generates and saves analysis images comparing predictions with ground truth.

    Args:
        args: The command-line arguments.
        device: The device to run inference on.
    """
    predictions_dir = 'predictions_analysis'
    os.makedirs(predictions_dir, exist_ok=True)
    
    image_size = (args.image_size_h, args.image_size_w)
    test_csv = f'{args.base_path}/test.csv'

    testdf = pd.read_csv(test_csv)
    testset = SegmentationDataset(testdf, get_valid_augs(image_size), image_size)
    testloader = DataLoader(testset, batch_size=args.batch_size)

    model, _ = get_model(args, device)
    logging.info(f"Starting prediction and visualization for {len(testset)} images.")

    with torch.no_grad():
        for i, (image, gt_mask) in enumerate(tqdm(testloader, desc="Generating analysis images")):
            image_path = testdf.iloc[i]['raw']
            
            image_dev = image.to(device)
            logits_mask = model(image_dev)
            pred_mask = torch.sigmoid(logits_mask) > 0.5

            show_image_trio(image, gt_mask, pred_mask.cpu(), image_path, i, predictions_dir)

    logging.info(f"Analysis complete. Images saved to '{predictions_dir}'.")

def predict_and_save_original_size(args: argparse.Namespace, device: torch.device):
    """
    Generates predictions and saves them as images with their original dimensions.

    Args:
        args: The command-line arguments.
        device: The device to run inference on.
    """
    predictions_dir = 'predictions_original_size'
    os.makedirs(predictions_dir, exist_ok=True)

    image_size = (args.image_size_h, args.image_size_w)
    data_csv = f'{args.base_path}/data.csv'
    dimensions_csv_path = f'{args.base_path}/image_dimensions.csv'

    df = pd.read_csv(data_csv)
    dataset = SegmentationDataset(df, get_valid_augs(image_size), image_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    
    dims_df = pd.read_csv(dimensions_csv_path).drop_duplicates(subset=['Image ID'])
    dimension_lookup = {row['Image ID']: (row['Width'], row['Height']) for _, row in dims_df.iterrows()}
    
    model, _ = get_model(args, device)
    logging.info(f"Starting prediction for {len(dataset)} images to be saved in original size.")

    with torch.no_grad():
        current_index = 0
        for images, _ in tqdm(dataloader, desc="Predicting and resizing"):
            images_dev = images.to(device)
            
            logits = model(images_dev)
            preds = torch.sigmoid(logits) > 0.5

            for i in range(preds.shape[0]):
                if current_index >= len(df):
                    break
                
                pred_mask_tensor = preds[i].cpu()
                image_path = df.iloc[current_index]['raw']
                image_filename = os.path.basename(image_path)
                
                if image_filename in dimension_lookup:
                    w, h = dimension_lookup[image_filename]
                    pred_mask_np = pred_mask_tensor.squeeze().numpy()
                    resized_mask = cv2.resize(pred_mask_np.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                    
                    output_path = os.path.join(predictions_dir, image_filename)
                    cv2.imwrite(output_path, resized_mask * 255)
                else:
                    logging.warning(f"Dimensions not found for {image_filename}. Skipping resize.")
                
                current_index += 1

    logging.info(f"Processing complete. Resized predictions saved to '{predictions_dir}'.")

def parse_args() -> argparse.Namespace:
    """Parses command-line arguments for prediction."""
    parser = argparse.ArgumentParser(description="Predict with a segmentation model.")
    parser.add_argument('--model_type', type=str, default='smp', choices=['unet', 'smp'], help="Type of model to use")
    parser.add_argument('--architecture', type=str, default='Unet', help="Architecture for SMP model")
    parser.add_argument('--encoder', type=str, default='efficientnet-b5', help="Encoder for SMP model")
    parser.add_argument('--base_path', type=str, default='/home/rojan/Documents/Flush', help="Base path for data files")
    parser.add_argument('--image_size_h', type=int, default=512, help="Image height")
    parser.add_argument('--image_size_w', type=int, default=128, help="Image width")
    parser.add_argument('--batch_size', type=int, default=1, help="Batch size for prediction")
    parser.add_argument('--mode', type=str, default='all', choices=['visualize', 'save', 'all'], help="Prediction mode")
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    setup_logging()
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {DEVICE}")

    if args.mode in ['visualize', 'all']:
        predict_and_visualize(args, DEVICE)
    if args.mode in ['save', 'all']:
        predict_and_save_original_size(args, DEVICE) 