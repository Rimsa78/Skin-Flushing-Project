import pandas as pd

def analyze_patient_data(csv_file):
    """
    Analyzes patient data from a CSV file to group images by patient and timestamp.

    Args:
        csv_file (str): The path to the input CSV file.
    """
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"Error: The file '{csv_file}' was not found.")
        return

    # Count images per group
    group_counts = df['Group'].value_counts()

    # Group by patient ID
    patient_groups = df.groupby('Name_ID')

    print("Patient Data Analysis:")
    print(f"Total number of patients: {len(patient_groups)}")
    print("=" * 30)
    print("Image counts per group:")
    for group_name, count in group_counts.items():
        print(f"  - {group_name}: {count}")
    print("=" * 30)

    # Iterate through each patient group
    for name_id, group in patient_groups:
        print(f"Patient ID: {name_id}")
        
        # Sort images by timestamp
        sorted_images = group.sort_values(by='Time')
        
        for _, row in sorted_images.iterrows():
            image_id = row['id']
            timestamp = row['Time']
            print(f"  - Image ID: {image_id}, Timestamp: {timestamp}")
            
        print("-" * 20)

if __name__ == '__main__':
    info_csv_file = 'info.csv'
    analyze_patient_data(info_csv_file) 