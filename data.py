"""
This module defines the data loading and preprocessing pipeline for the segmentation task.
It includes the custom PyTorch Dataset class and data augmentation functions.
"""
from typing import Tuple, Dict, Any

import cv2
import numpy as np
import torch
import albumentations as A
from torch.utils.data import Dataset


def get_train_augs(image_size: Tuple[int, int]) -> A.Compose:
    """
    Defines the augmentation pipeline for the training dataset.

    Args:
        image_size: A tuple representing the target image size (height, width).
                    This is included for potential future use where augmentations
                    might depend on image size, but is currently unused.

    Returns:
        An Albumentations composition of transforms.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5, 
                           border_mode=cv2.BORDER_CONSTANT, value=0),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.5,
                               border_mode=cv2.BORDER_CONSTANT, value=0),
            A.GridDistortion(p=0.5, border_mode=cv2.BORDER_CONSTANT, value=0),
            A.OpticalDistortion(distort_limit=0.1, shift_limit=0.1, p=0.5, 
                                border_mode=cv2.BORDER_CONSTANT, value=0),
        ], p=0.3),
        A.OneOf([
            A.HueSaturationValue(10,15,10),
            A.CLAHE(clip_limit=2),
            A.RandomBrightnessContrast(),            
        ], p=0.3),
    ])

def get_valid_augs(image_size: Tuple[int, int]) -> A.Compose:
    """
    Defines the augmentation pipeline for the validation dataset.

    Args:
        image_size: A tuple representing the target image size (height, width).
                    This is included for potential future use where augmentations
                    might depend on image size, but is currently unused.

    Returns:
        An empty Albumentations composition as no augmentations are applied.
    """
    return A.Compose([])  # No augmentations for validation

class SegmentationDataset(Dataset):
    """
    Custom PyTorch Dataset for image segmentation.

    Reads image and mask paths from a DataFrame, loads them, applies augmentations,
    and preprocesses them into tensors suitable for model training.
    """
    def __init__(self, df: pd.DataFrame, augmentations: A.Compose, image_size: Tuple[int, int]):
        """
        Args:
            df: DataFrame containing file paths for images and masks.
            augmentations: An Albumentations composition of transforms to be applied.
            image_size: A tuple representing the target image size (height, width).
        """
        self.df = df
        self.augmentations = augmentations
        self.image_size = image_size

    def __len__(self) -> int:
        """Returns the total number of samples in the dataset."""
        return len(self.df)
   
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves and preprocesses a single sample from the dataset.

        Args:
            idx: The index of the sample to retrieve.

        Returns:
            A tuple containing the processed image and mask tensors.
        """
        row = self.df.iloc[idx]
        image_path = row.raw
        mask_path = row['mask']

        image = self._load_image(image_path)
        mask = self._load_mask(mask_path)

        if self.augmentations:
            augmented = self.augmentations(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        image_tensor = self._preprocess_image(image)
        mask_tensor = self._preprocess_mask(mask)

        return image_tensor, mask_tensor

    def _load_image(self, image_path: str) -> np.ndarray:
        """Loads an image from a file path and resizes it."""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return cv2.resize(image, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)

    def _load_mask(self, mask_path: str) -> np.ndarray:
        """Loads a mask from a file path and resizes it."""
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        return cv2.resize(mask, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST)

    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Converts a numpy image to a preprocessed torch tensor."""
        image = np.transpose(image, (2, 0, 1)).astype(np.float32)
        return torch.from_numpy(image) / 255.0

    def _preprocess_mask(self, mask: np.ndarray) -> torch.Tensor:
        """Converts a numpy mask to a preprocessed torch tensor."""
        mask = (mask > 127).astype(np.uint8) * 255
        
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        mask = np.expand_dims(mask, axis=0).astype(np.float32)
        mask_tensor = torch.from_numpy(mask)
        return (mask_tensor > 0.5).float() 