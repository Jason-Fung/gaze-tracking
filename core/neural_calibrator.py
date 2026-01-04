# Curiosity Modeling System - Neural Gaze Calibration
# Real-time active learning with MLP for gaze prediction
#
# This module implements a small neural network that learns to map
# iris positions to screen coordinates through continuous cursor tracking.

import logging
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Optional, Tuple, List, Deque
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json
import time

logger = logging.getLogger(__name__)


@dataclass
class GazeSample:
    """A single training sample for gaze calibration."""
    # Input features
    left_iris_x: float
    left_iris_y: float
    right_iris_x: float
    right_iris_y: float
    
    # Target (cursor/gaze position)
    screen_x: float
    screen_y: float
    
    # Metadata
    timestamp: float
    
    def to_input_tensor(self) -> torch.Tensor:
        """Convert to input tensor."""
        return torch.tensor([
            self.left_iris_x,
            self.left_iris_y,
            self.right_iris_x,
            self.right_iris_y
        ], dtype=torch.float32)
    
    def to_target_tensor(self) -> torch.Tensor:
        """Convert to target tensor."""
        return torch.tensor([
            self.screen_x,
            self.screen_y
        ], dtype=torch.float32)


class GazeMLP(nn.Module):
    """Deep MLP for gaze prediction.
    
    Maps iris positions to screen coordinates using a deeper network.
    """
    
    def __init__(self, input_size: int = 4, hidden_sizes: List[int] = None, output_size: int = 2):
        super().__init__()
        
        # Deeper network architecture
        if hidden_sizes is None:
            hidden_sizes = [64, 128, 128, 64, 32]  # 5 hidden layers
        
        layers = []
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            # Only add dropout to middle layers
            if i < len(hidden_sizes) - 1:
                layers.append(nn.Dropout(0.15))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        # Sigmoid to keep output in [0, 1] range (normalized screen coords)
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class NeuralGazeCalibrator:
    """Real-time active learning gaze calibrator.
    
    Continuously learns to map iris positions to screen coordinates
    by tracking cursor position during normal use.
    """
    
    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        learning_rate: float = 0.005,
        buffer_size: int = 1000,
        batch_size: int = 32,
        min_samples_for_training: int = 50,
        train_interval: int = 10,  # Train every N samples
        model_path: Optional[Path] = None
    ):
        """Initialize the neural gaze calibrator.
        
        Args:
            screen_width: Screen width for normalization
            screen_height: Screen height for normalization
            learning_rate: Learning rate for optimizer
            buffer_size: Max samples to keep in replay buffer
            batch_size: Batch size for training
            min_samples_for_training: Minimum samples before training starts
            train_interval: Train after every N new samples
            model_path: Path to save/load model
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.learning_rate = learning_rate
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.min_samples_for_training = min_samples_for_training
        self.train_interval = train_interval
        self.model_path = model_path or Path("gaze_model.pt")
        
        # Device
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Model
        self.model = GazeMLP().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Replay buffer for experience replay
        self.replay_buffer: Deque[GazeSample] = deque(maxlen=buffer_size)
        
        # Training state
        self.is_calibrated = False
        self.samples_since_last_train = 0
        self.total_samples = 0
        self.total_train_steps = 0
        self.current_loss = float('inf')
        
        # Try to load existing model
        if self.model_path.exists():
            self.load_model()
        
        logger.info("NeuralGazeCalibrator initialized")
    
    def add_sample(
        self,
        left_iris_ratio: Tuple[float, float],
        right_iris_ratio: Tuple[float, float],
        cursor_x: float,
        cursor_y: float
    ):
        """Add a new training sample.
        
        Args:
            left_iris_ratio: (x, y) ratio for left iris
            right_iris_ratio: (x, y) ratio for right iris
            cursor_x: Cursor X position (pixels)
            cursor_y: Cursor Y position (pixels)
        """
        # Normalize cursor position to [0, 1]
        norm_x = cursor_x / self.screen_width
        norm_y = cursor_y / self.screen_height
        
        sample = GazeSample(
            left_iris_x=left_iris_ratio[0],
            left_iris_y=left_iris_ratio[1],
            right_iris_x=right_iris_ratio[0],
            right_iris_y=right_iris_ratio[1],
            screen_x=norm_x,
            screen_y=norm_y,
            timestamp=time.time()
        )
        
        self.replay_buffer.append(sample)
        self.total_samples += 1
        self.samples_since_last_train += 1
        
        # Train periodically
        if (self.samples_since_last_train >= self.train_interval and 
            len(self.replay_buffer) >= self.min_samples_for_training):
            self._train_step()
            self.samples_since_last_train = 0
    
    def predict(
        self,
        left_iris_ratio: Tuple[float, float],
        right_iris_ratio: Tuple[float, float]
    ) -> Tuple[float, float]:
        """Predict screen gaze position.
        
        Args:
            left_iris_ratio: (x, y) ratio for left iris
            right_iris_ratio: (x, y) ratio for right iris
            
        Returns:
            (x, y) screen coordinates
        """
        if not self.is_calibrated:
            # Fallback to simple linear mapping
            avg_x = (left_iris_ratio[0] + right_iris_ratio[0]) / 2
            avg_y = (left_iris_ratio[1] + right_iris_ratio[1]) / 2
            return (
                (1 - avg_x) * self.screen_width,
                avg_y * self.screen_height
            )
        
        # Prepare input
        input_tensor = torch.tensor([
            left_iris_ratio[0],
            left_iris_ratio[1],
            right_iris_ratio[0],
            right_iris_ratio[1]
        ], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            output = self.model(input_tensor)
        
        # Denormalize
        pred_x = output[0, 0].item() * self.screen_width
        pred_y = output[0, 1].item() * self.screen_height
        
        # Clamp to screen bounds
        pred_x = max(0, min(self.screen_width, pred_x))
        pred_y = max(0, min(self.screen_height, pred_y))
        
        return (pred_x, pred_y)
    
    def _train_step(self):
        """Perform a single training step using replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            return
        
        self.model.train()
        
        # Sample a batch
        indices = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
        samples = [self.replay_buffer[i] for i in indices]
        
        # Build batch tensors
        inputs = torch.stack([s.to_input_tensor() for s in samples]).to(self.device)
        targets = torch.stack([s.to_target_tensor() for s in samples]).to(self.device)
        
        # Forward pass
        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        self.current_loss = loss.item()
        self.total_train_steps += 1
        
        # Mark as calibrated after enough training
        if self.total_train_steps >= 10 and self.current_loss < 0.1:
            self.is_calibrated = True
        
        if self.total_train_steps % 50 == 0:
            logger.info(f"Training step {self.total_train_steps}: loss={self.current_loss:.4f}")
    
    def force_train(self, epochs: int = 10):
        """Force training on all available data.
        
        Useful after collecting calibration points.
        """
        if len(self.replay_buffer) < self.min_samples_for_training:
            logger.warning(f"Not enough samples for training: {len(self.replay_buffer)}")
            return
        
        logger.info(f"Force training for {epochs} epochs on {len(self.replay_buffer)} samples")
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = max(1, len(self.replay_buffer) // self.batch_size)
            
            for _ in range(num_batches):
                self._train_step()
                total_loss += self.current_loss
            
            avg_loss = total_loss / num_batches
            logger.info(f"Epoch {epoch + 1}/{epochs}: avg_loss={avg_loss:.4f}")
        
        self.is_calibrated = True
    
    def save_model(self):
        """Save model to disk."""
        state = {
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'screen_width': self.screen_width,
            'screen_height': self.screen_height,
            'total_samples': self.total_samples,
            'total_train_steps': self.total_train_steps,
            'is_calibrated': self.is_calibrated
        }
        torch.save(state, self.model_path)
        logger.info(f"Model saved to {self.model_path}")
    
    def load_model(self):
        """Load model from disk."""
        try:
            state = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state['model_state'])
            self.optimizer.load_state_dict(state['optimizer_state'])
            self.total_samples = state.get('total_samples', 0)
            self.total_train_steps = state.get('total_train_steps', 0)
            self.is_calibrated = state.get('is_calibrated', False)
            logger.info(f"Model loaded from {self.model_path}")
        except RuntimeError as e:
            # Architecture mismatch - delete old model
            logger.warning(f"Model architecture changed, starting fresh: {e}")
            self.model_path.unlink(missing_ok=True)
        except Exception as e:
            logger.warning(f"Failed to load model: {e}")
    
    def get_statistics(self) -> dict:
        """Get calibration statistics."""
        return {
            'is_calibrated': self.is_calibrated,
            'total_samples': self.total_samples,
            'buffer_size': len(self.replay_buffer),
            'total_train_steps': self.total_train_steps,
            'current_loss': self.current_loss,
            'device': str(self.device)
        }
    
    def reset(self):
        """Reset the calibrator."""
        self.replay_buffer.clear()
        self.model = GazeMLP().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.is_calibrated = False
        self.samples_since_last_train = 0
        self.total_samples = 0
        self.total_train_steps = 0
        self.current_loss = float('inf')
        logger.info("Calibrator reset")
