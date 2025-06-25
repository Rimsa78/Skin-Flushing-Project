import pandas as pd
from sklearn.model_selection import train_test_split

def create_data_split(input_csv, train_csv, valid_csv, test_csv):
    """
    Splits the dataset into training, validation, and test sets based on patient_id,
    with stratification on the 'class' column.
    """
    try:
        df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"Error: The file '{input_csv}' was not found.")
        return

    # Create a DataFrame with unique patients and their classes
    patient_df = df[['patient_id', 'class']].drop_duplicates().reset_index(drop=True)

    # Define the number of patients for each set
    n_train = 90
    n_valid = 10
    n_test = 20

    if len(patient_df) < (n_train + n_valid + n_test):
        print("Error: Not enough unique patients for the specified split sizes.")
        return

    # Split test set first
    train_valid_patients, test_patients = train_test_split(
        patient_df,
        test_size=n_test,
        random_state=42,
        stratify=patient_df['class']
    )

    # Split train and validation sets
    train_patients, valid_patients = train_test_split(
        train_valid_patients,
        test_size=n_valid,
        random_state=42,
        stratify=train_valid_patients['class']
    )

    # Get the patient IDs for each set
    train_ids = train_patients['patient_id']
    valid_ids = valid_patients['patient_id']
    test_ids = test_patients['patient_id']

    # Create the final DataFrames
    train_df = df[df['patient_id'].isin(train_ids)]
    valid_df = df[df['patient_id'].isin(valid_ids)]
    test_df = df[df['patient_id'].isin(test_ids)]

    # Save to CSV files
    train_df.to_csv(train_csv, index=False)
    valid_df.to_csv(valid_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print("Data splitting complete.")
    print(f"Training set: {len(train_df)} images, {len(train_ids)} patients. Saved to '{train_csv}'")
    print(f"Validation set: {len(valid_df)} images, {len(valid_ids)} patients. Saved to '{valid_csv}'")
    print(f"Test set: {len(test_df)} images, {len(test_ids)} patients. Saved to '{test_csv}'")
    
    print("\nClass distribution in each set (by patient):")
    print("\nTraining set:")
    print(train_patients['class'].value_counts(normalize=True))
    print("\nValidation set:")
    print(valid_patients['class'].value_counts(normalize=True))
    print("\nTest set:")
    print(test_patients['class'].value_counts(normalize=True))


if __name__ == '__main__':
    DATA_FILE = 'data.csv'
    TRAIN_FILE = 'train.csv'
    VALID_FILE = 'valid.csv'
    TEST_FILE = 'test.csv'
    create_data_split(DATA_FILE, TRAIN_FILE, VALID_FILE, TEST_FILE) 