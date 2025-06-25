"""
This module defines the neural network architectures for image segmentation.
It includes a generic class for models from the segmentation-models-pytorch library
and a standard implementation of a U-Net model.
"""
from typing import Tuple

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.losses import DiceLoss


class SMPModel(nn.Module):
    """
    A wrapper for models from the segmentation-models-pytorch (SMP) library.

    This class allows for dynamic selection of SMP architectures (e.g., Unet, FPN)
    and encoders. It also integrates a combined Dice and BCE loss function.
    """
    def __init__(self, architecture: str, encoder_name: str, encoder_weights: str, in_channels: int, classes: int):
        """
        Args:
            architecture: The model architecture from SMP (e.g., 'Unet', 'FPN').
            encoder_name: The name of the encoder backbone.
            encoder_weights: The pretrained weights to use for the encoder.
            in_channels: The number of input channels in the image.
            classes: The number of output classes (segmentation masks).
        """
        super().__init__()
        
        try:
            model_class = getattr(smp, architecture)
        except AttributeError:
            raise AttributeError(f"Model architecture '{architecture}' not found in segmentation_models_pytorch.")
        
        self.arc = model_class(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None
        )

    def forward(self, images: torch.Tensor, masks: torch.Tensor = None) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the SMP model.

        If masks are provided, it computes and returns the combined loss. Otherwise,
        it returns only the model logits.

        Args:
            images: The input batch of images.
            masks: The ground truth masks (optional).

        Returns:
            If masks are provided, a tuple of (logits, loss).
            Otherwise, just the logits.
        """
        logits = self.arc(images)
        if masks is not None:
            loss1 = DiceLoss(mode='binary')(logits, masks)
            loss2 = nn.BCEWithLogitsLoss()(logits, masks)
            return logits, loss1 + loss2
        return logits


class DoubleConv(nn.Module):
    """A block of two consecutive 3x3 convolutional layers, each followed by Batch Normalization and ReLU."""
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling block: a maxpool followed by a DoubleConv block."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling block: an up-convolution followed by a DoubleConv block."""
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Pad x1 to the size of x2
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """A 1x1 convolution to produce the final output mask."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class UNet(nn.Module):
    """
    A standard U-Net architecture implementation.
    
    The model consists of an encoding path (downsampling) and a decoding path (upsampling)
    with skip connections.
    """
    def __init__(self, n_channels: int, n_classes: int, bilinear: bool = True):
        """
        Args:
            n_channels: Number of input channels.
            n_classes: Number of output classes.
            bilinear: If True, use bilinear upsampling. Otherwise, use transposed convolutions.
        """
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor, masks: torch.Tensor = None) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the U-Net model.

        If masks are provided, it computes and returns the BCE loss. Otherwise,
        it returns only the model logits.

        Args:
            x: The input batch of images.
            masks: The ground truth masks (optional).

        Returns:
            If masks are provided, a tuple of (logits, loss).
            Otherwise, just the logits.
        """
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        
        if masks is not None:
            loss = nn.BCEWithLogitsLoss()(logits, masks)
            return logits, loss
            
        return logits 