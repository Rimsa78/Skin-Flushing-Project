import pandas as pd
import os

def create_final_report(areas_csv, data_csv, ground_truth_excel, output_csv):
    """
    Merges mask area data with patient, class, and pixel information.

    Args:
        areas_csv (str): Path to the CSV with mask areas.
        data_csv (str): Path to the main data CSV with patient info.
        ground_truth_excel (str): Path to the Excel file with ground truth pixel data.
        output_csv (str): Path for the final output CSV file.
    """
    try:
        areas_df = pd.read_csv(areas_csv)
        data_df = pd.read_csv(data_csv)
        pixel_df = pd.read_excel(ground_truth_excel)
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure all input files exist.")
        return
    except Exception as e:
        print(f"An error occurred: {e}")
        print("Please ensure 'openpyxl' is installed to read Excel files: pip install openpyxl")
        return

    # Create a common 'Image_ID' column in data_df by extracting the filename
    data_df['Image_ID'] = data_df['raw'].apply(os.path.basename)

    # Select relevant columns from data_df
    info_to_merge = data_df[['Image_ID', 'patient_id', 'timestamp', 'class']]

    # Merge the areas and patient info
    combined_df = pd.merge(areas_df, info_to_merge, on='Image_ID', how='left')
    
    # Prepare the pixel dataframe for merging
    if 'id' in pixel_df.columns and 'Pixel' in pixel_df.columns:
        pixel_df.rename(columns={'id': 'Image_ID', 'Pixel': 'pixel'}, inplace=True)
        # Ensure the key is the same type for merging
        pixel_df['Image_ID'] = pixel_df['Image_ID'].astype(str) + '.png'
        final_df = pd.merge(combined_df, pixel_df[['Image_ID', 'pixel']], on='Image_ID', how='left')
    else:
        print("Error: 'ground_truth.xlsx' must contain 'id' and 'Pixel' columns.")
        return

    # Reorder columns for the final report
    final_df = final_df[['Image_ID', 'patient_id', 'timestamp', 'class', 'Areas', 'pixel']]

    # Save the final dataframe
    final_df.to_csv(output_csv, index=False)
    print(f"Successfully created the final report at '{output_csv}'")

if __name__ == '__main__':
    AREAS_FILE = 'mask_areas.csv'
    DATA_FILE = 'data.csv'
    GROUND_TRUTH_FILE = '/home/rojan/Documents/Flush/ground_truth.xlsx'
    OUTPUT_FILE = 'final_analysis.csv'
    create_final_report(AREAS_FILE, DATA_FILE, GROUND_TRUTH_FILE, OUTPUT_FILE) 