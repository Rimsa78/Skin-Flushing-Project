# Flush Segmentation and Classification Project

This project contains a full pipeline for medical image analysis
1.  A deep learning pipeline for image segmentation using U-Net and other architectures. 
2.  A machine learning pipeline for patient classification using Support Vector Machines (SVM) based on the segmentation results.

## Project Structure

The codebase is organized into the following components:

```
Flush_organized/
│
├── data.py               # Handles dataset creation and data augmentations.
├── model.py              # Defines model architectures (U-Net and SMP models).
├── train.py              # Main script for training the segmentation model.
├── eval.py               # Script for evaluating the segmentation model.
├── predict.py            # Script for running inference and saving predictions.
├── utils.py              # Contains helper functions, e.g., for visualization.
├── train.sh              # Bash script to easily run the training process.
├── requirements.txt      # Lists all project dependencies.
├── .gitignore            # Specifies files to be ignored by Git.
│
└── classification/
    ├── train_svm_classifier.py         # Trains SVM on raw area ratios.
    └── train_svm_classifier_3_scale.py # Trains SVM on 3-point scaled features.
```

## Setup

Follow these steps to set up the project environment.

### 1. Clone the Repository

Clone this repository to your local machine:

```bash
git clone <your-repo-url>
cd Flush_organized
```

### 2. Install Dependencies

It is recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

Install the required packages using pip:

```bash
pip install -r requirements.txt
```

## Data Preparation

The pipeline expects a specific data structure. Ensure your data is organized as follows, and update the `BASE_PATH` in the scripts or `train.sh` if your data is located elsewhere.

- **`train.csv`, `valid.csv`, `test.csv`**: These files should contain paths to the raw images and their corresponding masks.
- **`data.csv`**: A master CSV containing information about all data samples.
- **`image_dimensions.csv`**: Contains the original dimensions (Width, Height) of each image, used for resizing predictions back to their original size.

The paths in these CSV files should be accessible from where you run the scripts.

## How to Use

### Training

The easiest way to start training is by using the provided `train.sh` script.

1.  **Configure `train.sh`**:
    Open `Flush_organized/train.sh` and modify the parameters under the "Configuration" section to fit your needs. You can set the model type, architecture, encoder, learning rate, epochs, data paths, and more.

    ```bash
    # Example configuration in train.sh
    MODEL_TYPE="smp"
    ARCHITECTURE="Unet"
    ENCODER="efficientnet-b5"
    EPOCHS=50
    LR=0.00034
    BASE_PATH="/path/to/your/data/parent/folder"
    ```

2.  **Run the script**:
    Make the script executable and run it.

    ```bash
    chmod +x train.sh
    ./train.sh
    ```

Alternatively, you can run `train.py` directly with command-line arguments:

```bash
python train.py --architecture FPN --encoder resnet34 --epochs 25 --lr 0.001
```

### Evaluation

To evaluate a trained model on the test set, run the `eval.py` script. Make sure the arguments match the model you want to evaluate.

```bash
python eval.py \
    --model_type smp \
    --architecture Unet \
    --encoder efficientnet-b5 \
    --base_path /path/to/your/data
```

### Prediction

The `predict.py` script can be used to generate masks for the test set. It has two modes:

-   `visualize`: Saves analysis images comparing the raw image, ground truth mask, and predicted mask.
-   `save`: Saves the predicted masks resized to their original dimensions.
-   `all`: Runs both `visualize` and `save` modes.

```bash
python predict.py \
    --model_type smp \
    --architecture Unet \
    --encoder efficientnet-b5 \
    --base_path /path/to/your/data \
    --mode all
```

## Machine Learning Classification

Beyond image segmentation, this project includes a machine learning component for patient classification based on the segmented areas. This is handled by the scripts in the `classification/` directory.

These scripts expect a `final_analysis.csv` file to be present in the root `Flush/` directory, which should be the output from a feature extraction process run on the segmentation masks.

### Classification Scripts

Two distinct feature engineering strategies are implemented:

1.  **`classification/train_svm_classifier.py`**:
    -   **Features**: Uses the raw area ratios (`Aj = Sj / L`) directly as features. `Sj` represents the segmented areas and `L` is a reference area.
    -   **Purpose**: Trains an SVM classifier for each patient class (`BP`, `DP`, `SZ`) against the healthy control (`HC`) baseline.
    -   **Output**: Generates a detailed classification report (`all_classification_reports.csv`) and confusion matrix plots for each comparison (e.g., `confusion_matrix_HC_vs_BP.png`).

2.  **`classification/train_svm_classifier_3_scale.py`**:
    -   **Features**: Applies a 3-point scaling rule to the normalized area values, converting continuous ratios into discrete scores (0, 1, 2).
    -   **Purpose**: Similar to the first script, but trains the SVM on these scaled features.
    -   **Output**: Saves its results separately as `all_classification_reports_3_scale.csv` and corresponding confusion matrix plots.

### How to Run

Navigate to the `Flush_organized/` directory to run these scripts. Ensure the required `final_analysis.csv` is present in the parent `Flush/` directory.

```bash
# To run the classifier with raw area ratios
python classification/train_svm_classifier.py

# To run the classifier with 3-point scaled features
python classification/train_svm_classifier_3_scale.py
``` 