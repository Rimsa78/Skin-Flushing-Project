import os
import csv

def create_filepath_csv(raw_folder, mask_folder, output_csv):
    """
    Creates a CSV file with paths to raw and mask images.

    Args:
        raw_folder (str): Path to the folder with raw images.
        mask_folder (str): Path to the folder with mask images.
        output_csv (str): Path to the output CSV file.
    """
    mask_files = {os.path.splitext(f)[0] for f in os.listdir(mask_folder) if f.lower().endswith('.png')}

    with open(output_csv, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(['raw', 'mask'])

        for image_id in sorted(mask_files, key=int):
            raw_path = os.path.abspath(os.path.join(raw_folder, f"{image_id}.png"))
            mask_path = os.path.abspath(os.path.join(mask_folder, f"{image_id}.png"))

            if os.path.exists(raw_path):
                csv_writer.writerow([raw_path, mask_path])
            else:
                print(f"Warning: Raw image not found for mask {mask_path}")


if __name__ == '__main__':
    raw_image_folder = 'Raw'
    mask_image_folder = 'Mask'
    output_filepath_csv = 'filepaths.csv'

    if not os.path.exists(raw_image_folder):
        print(f"Error: The folder '{raw_image_folder}' does not exist.")
    elif not os.path.exists(mask_image_folder):
        print(f"Error: The folder '{mask_image_folder}' does not exist.")
    else:
        create_filepath_csv(raw_image_folder, mask_image_folder, output_filepath_csv)
        print(f"File paths saved to {output_filepath_csv}") 