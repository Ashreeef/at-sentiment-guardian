"""Utility helper functions."""

import torch
import numpy as np
import random
from typing import Dict, Any
import json


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_metadata(filepath: str = 'data/processed/metadata.json') -> Dict[str, Any]:
    """
    Load metadata from JSON file.
    
    Args:
        filepath: Path to metadata file
        
    Returns:
        Metadata dictionary
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_metadata(metadata: Dict[str, Any], filepath: str = 'data/processed/metadata.json'):
    """
    Save metadata to JSON file.
    
    Args:
        metadata: Metadata dictionary
        filepath: Path to save metadata
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def count_parameters(model) -> int:
    """
    Count trainable parameters in a PyTorch model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
