import os
from PIL import Image
import csv

def get_image_dimensions(folder_path, output_csv):
    """
    Iterates through images in a folder, gets their dimensions,
    and saves the info to a CSV file.

    Args:
        folder_path (str): The path to the folder containing images.
        output_csv (str): The path to the output CSV file.
    """
    with open(output_csv, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(['Image ID', 'Width', 'Height'])

        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')):
                try:
                    img_path = os.path.join(folder_path, filename)
                    with Image.open(img_path) as img:
                        width, height = img.size
                        csv_writer.writerow([filename, width, height])
                except Exception as e:
                    print(f"Error processing {filename}: {e}")

if __name__ == '__main__':
    mask_folder = 'Mask'
    output_file = 'image_dimensions.csv'
    if not os.path.exists(mask_folder):
        print(f"Error: The folder '{mask_folder}' does not exist in the current directory.")
    else:
        get_image_dimensions(mask_folder, output_file)
        print(f"Image dimensions saved to {output_file}") 