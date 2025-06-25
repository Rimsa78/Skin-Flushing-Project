import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm

def calculate_areas_from_masks(directory_path, output_csv):
    """
    Calculates the areas of the top 4 objects in segmented masks
    and saves the results to a CSV file.

    Args:
        directory_path (str): The path to the directory containing mask images.
        output_csv (str): The path for the output CSV file.
    """
    if not os.path.isdir(directory_path):
        print(f"Error: Directory not found at '{directory_path}'")
        return

    results = []
    
    # Process each file in the directory
    for filename in tqdm(os.listdir(directory_path), desc="Calculating Mask Areas"):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            image_path = os.path.join(directory_path, filename)
            
            # Read the mask
            mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            if mask is None:
                print(f"Warning: Could not read image {filename}. Skipping.")
                continue

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Calculate and sort areas
            areas = sorted([cv2.contourArea(c) for c in contours], reverse=True)
            
            # Get top 4 areas, padding with 0 if fewer than 4 objects
            top_4_areas = (areas + [0, 0, 0, 0])[:4]
            
            results.append({'Image_ID': filename, 'Areas': top_4_areas})

    # Save to CSV
    if results:
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        print(f"Successfully calculated and saved areas to '{output_csv}'")
    else:
        print("No valid mask images were found to process.")

if __name__ == '__main__':
    MASKS_DIR = 'predictions_original_size'
    OUTPUT_CSV = 'mask_areas.csv'
    calculate_areas_from_masks(MASKS_DIR, OUTPUT_CSV) 