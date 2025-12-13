"""
iTracker Model Implementation
Based on: "Eye Tracking for Everyone" (Krafka et al., CVPR 2016)
File: itracker_model.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import os
from pathlib import Path
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# 1. iTracker Model Architecture
# =============================================================================

class ITrackerModel(nn.Module):
    """
    iTracker CNN architecture for gaze estimation
    Inputs: left eye, right eye, face, face grid
    Output: 2D gaze point (x, y) on screen
    """

    def __init__(self):
        super(ITrackerModel, self).__init__()

        # Eye processing networks (shared weights for left and right)
        self.eye_model = nn.Sequential(
            # Conv1: 224x224 -> 54x54
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(96),

            # Conv2: 54x54 -> 26x26
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(256),

            # Conv3: 26x26
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            # Conv4: 26x26 -> 13x13
            nn.Conv2d(384, 64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # Face processing network
        self.face_model = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(96),

            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(256),

            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(384, 64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # Face grid processing (25x25 binary mask)
        self.face_grid_model = nn.Sequential(
            nn.Conv2d(1, 256, kernel_size=11, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            nn.Conv2d(256, 256, kernel_size=5, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # Flatten outputs
        self.eye_fc = nn.Linear(13 * 13 * 64, 128)
        self.face_fc = nn.Linear(13 * 13 * 64, 128)
        self.face_grid_fc = nn.Linear(256, 128)

        # Final fully connected layers
        self.fc1 = nn.Linear(128 * 4, 128)  # 2 eyes + face + grid
        self.fc2 = nn.Linear(128, 2)  # Output: (x, y) gaze coordinates

    def forward(self, left_eye, right_eye, face, face_grid):
        # Process left eye
        left_eye_feat = self.eye_model(left_eye)
        left_eye_feat = left_eye_feat.view(left_eye_feat.size(0), -1)
        left_eye_feat = torch.relu(self.eye_fc(left_eye_feat))

        # Process right eye
        right_eye_feat = self.eye_model(right_eye)
        right_eye_feat = right_eye_feat.view(right_eye_feat.size(0), -1)
        right_eye_feat = torch.relu(self.eye_fc(right_eye_feat))

        # Process face
        face_feat = self.face_model(face)
        face_feat = face_feat.view(face_feat.size(0), -1)
        face_feat = torch.relu(self.face_fc(face_feat))

        # Process face grid
        face_grid_feat = self.face_grid_model(face_grid)
        face_grid_feat = face_grid_feat.view(face_grid_feat.size(0), -1)
        face_grid_feat = torch.relu(self.face_grid_fc(face_grid_feat))

        # Concatenate all features
        combined = torch.cat([left_eye_feat, right_eye_feat, face_feat, face_grid_feat], dim=1)

        # Final prediction
        x = torch.relu(self.fc1(combined))
        gaze = self.fc2(x)

        return gaze


# =============================================================================
# 2. Dataset Loader (for training)
# =============================================================================

class GazeDataset(Dataset):
    """
    Generic gaze dataset loader
    Expects metadata.json with format:
    {
        "samples": [
            {
                "left_eye_path": "path/to/left_eye.jpg",
                "right_eye_path": "path/to/right_eye.jpg",
                "face_path": "path/to/face.jpg",
                "grid_path": "path/to/grid.npy",
                "gaze": [x, y]
            },
            ...
        ]
    }
    """

    def __init__(self, metadata_path, transform=None):
        self.metadata_path = Path(metadata_path)

        # Load metadata
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        self.samples = metadata['samples']
        self.transform = transform

        # Default transform if none provided
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

        logger.info(f"Loaded {len(self.samples)} samples from {metadata_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load images
        left_eye = cv2.imread(sample['left_eye_path'])
        left_eye = cv2.cvtColor(left_eye, cv2.COLOR_BGR2RGB)
        left_eye = Image.fromarray(left_eye)

        right_eye = cv2.imread(sample['right_eye_path'])
        right_eye = cv2.cvtColor(right_eye, cv2.COLOR_BGR2RGB)
        right_eye = Image.fromarray(right_eye)

        face = cv2.imread(sample['face_path'])
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = Image.fromarray(face)

        # Load face grid
        face_grid = np.load(sample['grid_path'])
        face_grid = torch.FloatTensor(face_grid).unsqueeze(0)

        # Load gaze
        gaze = torch.FloatTensor(sample['gaze'])

        # Apply transforms
        if self.transform:
            left_eye = self.transform(left_eye)
            right_eye = self.transform(right_eye)
            face = self.transform(face)

        return {
            'left_eye': left_eye,
            'right_eye': right_eye,
            'face': face,
            'face_grid': face_grid,
            'gaze': gaze
        }


# =============================================================================
# 3. Training Pipeline
# =============================================================================

class ITrackerTrainer:
    """Training pipeline for iTracker model"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        self.train_losses = []
        self.val_losses = []

        logger.info(f"Trainer initialized on device: {device}")

    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        for batch in train_loader:
            left_eye = batch['left_eye'].to(self.device)
            right_eye = batch['right_eye'].to(self.device)
            face = batch['face'].to(self.device)
            face_grid = batch['face_grid'].to(self.device)
            gaze = batch['gaze'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(left_eye, right_eye, face, face_grid)
            loss = self.criterion(predictions, gaze)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                left_eye = batch['left_eye'].to(self.device)
                right_eye = batch['right_eye'].to(self.device)
                face = batch['face'].to(self.device)
                face_grid = batch['face_grid'].to(self.device)
                gaze = batch['gaze'].to(self.device)

                predictions = self.model(left_eye, right_eye, face, face_grid)
                loss = self.criterion(predictions, gaze)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def train(self, train_loader, val_loader, epochs=50, save_path='itracker_best.pth'):
        """Complete training loop"""
        best_val_loss = float('inf')

        logger.info("Starting training...")
        logger.info("=" * 60)

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            logger.info(f'Epoch {epoch + 1}/{epochs}')
            logger.info(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

            # Learning rate scheduling
            self.scheduler.step(val_loss)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), save_path)
                logger.info(f'✓ Model saved to {save_path}!')

            logger.info('-' * 60)

        logger.info("Training complete!")
        logger.info(f"Best validation loss: {best_val_loss:.4f}")

        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }

        with open('training_history.json', 'w') as f:
            json.dump(history, f, indent=2)

        logger.info("Training history saved to training_history.json")

        return history


# =============================================================================
# 4. Model Utilities
# =============================================================================

def load_trained_model(model_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Load a trained iTracker model"""
    model = ITrackerModel().to(device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        logger.info(f"Model loaded from {model_path}")
    else:
        logger.warning(f"Model file not found: {model_path}")
        logger.warning("Using randomly initialized model")

    model.eval()
    return model


def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_model_forward_pass():
    """Test model forward pass with dummy data"""
    logger.info("Testing model forward pass...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ITrackerModel().to(device)

    # Create dummy inputs
    batch_size = 4
    left_eye = torch.randn(batch_size, 3, 224, 224).to(device)
    right_eye = torch.randn(batch_size, 3, 224, 224).to(device)
    face = torch.randn(batch_size, 3, 224, 224).to(device)
    face_grid = torch.randn(batch_size, 1, 25, 25).to(device)

    # Forward pass
    with torch.no_grad():
        output = model(left_eye, right_eye, face, face_grid)

    logger.info(f"Input shapes:")
    logger.info(f"  Left eye: {left_eye.shape}")
    logger.info(f"  Right eye: {right_eye.shape}")
    logger.info(f"  Face: {face.shape}")
    logger.info(f"  Face grid: {face_grid.shape}")
    logger.info(f"Output shape: {output.shape}")
    logger.info(f"Sample output: {output[0]}")
    logger.info("✓ Forward pass successful!")

    # Count parameters
    param_count = count_parameters(model)
    logger.info(f"Total trainable parameters: {param_count:,}")


# =============================================================================
# 5. Training Script Example
# =============================================================================

def train_itracker_model(train_metadata_path, val_metadata_path,
                         batch_size=32, epochs=50):
    """
    Complete training script

    Usage:
        train_itracker_model(
            train_metadata_path='./data/train_metadata.json',
            val_metadata_path='./data/val_metadata.json',
            batch_size=32,
            epochs=50
        )
    """

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load datasets
    logger.info("Loading datasets...")
    train_dataset = GazeDataset(train_metadata_path)
    val_dataset = GazeDataset(val_metadata_path)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")

    # Initialize model
    logger.info("Initializing model...")
    model = ITrackerModel()

    # Train
    trainer = ITrackerTrainer(model, device=device)
    history = trainer.train(train_loader, val_loader, epochs=epochs)

    return model, history


# =============================================================================
# 6. Main
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='iTracker Model Training')
    parser.add_argument('--mode', type=str, default='test',
                        choices=['test', 'train'],
                        help='Mode: test or train')
    parser.add_argument('--train_data', type=str, default='./data/train_metadata.json',
                        help='Path to training metadata')
    parser.add_argument('--val_data', type=str, default='./data/val_metadata.json',
                        help='Path to validation metadata')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')

    args = parser.parse_args()

    if args.mode == 'test':
        # Test model architecture
        test_model_forward_pass()

    elif args.mode == 'train':
        # Train model
        if not os.path.exists(args.train_data):
            logger.error(f"Training data not found: {args.train_data}")
            logger.error("Please prepare your dataset first!")
        else:
            train_itracker_model(
                args.train_data,
                args.val_data,
                args.batch_size,
                args.epochs
            )