#!/bin/bash

# Script to run the training process with configurable parameters

# --- Configuration ---
# 'smp' or 'unet'
MODEL_TYPE="smp"

# SMP architecture (e.g., Unet, FPN, Linknet, PSPNet)
ARCHITECTURE="Unet"

# Encoder for the SMP model
ENCODER="efficientnet-b5"

# Pretrained weights for the encoder
ENCODER_WEIGHTS="imagenet"

# Number of training epochs
EPOCHS=50

# Learning rate
LR=0.00034

# Base path for data files
BASE_PATH="/home/rojan/Documents/Flush"

# Image dimensions
IMAGE_SIZE_H=512
IMAGE_SIZE_W=128

# Batch size
BATCH_SIZE=10
# --- End Configuration ---

# Activate your python environment if you have one
# source /path/to/your/venv/bin/activate

# Get the directory of the script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Run training
python "${SCRIPT_DIR}/train.py" \
    --model_type "$MODEL_TYPE" \
    --architecture "$ARCHITECTURE" \
    --encoder "$ENCODER" \
    --encoder_weights "$ENCODER_WEIGHTS" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --base_path "$BASE_PATH" \
    --image_size_h "$IMAGE_SIZE_H" \
    --image_size_w "$IMAGE_SIZE_W" \
    --batch_size "$BATCH_SIZE"

echo "Training finished." 