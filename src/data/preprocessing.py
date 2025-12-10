"""Preprocessing utilities for text data."""

import re
import pandas as pd
from typing import List, Tuple
import arabic_reshaper
from bidi.algorithm import get_display

def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text string
        
    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove mentions and hashtags (keep the text part)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep Arabic chars
    # Keep alphanumeric, Arabic, French accented chars, and basic punctuation
    text = re.sub(r'[^\w\s\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF àâäéèêëïîôùûüÿçÀÂÄÉÈÊËÏÎÔÙÛÜŸÇ.,!?;:\'-]', ' ', text)
    
    # Remove extra whitespace again
    text = ' '.join(text.split())
    
    return text.strip()


def normalize_arabic(text: str) -> str:
    """
    Normalize Arabic text.
    
    Args:
        text: Input Arabic text
        
    Returns:
        Normalized Arabic text
    """
    # Normalize different forms of alef
    text = re.sub("[إأآا]", "ا", text)
    
    # Normalize taa marboota
    text = re.sub("ة", "ه", text)
    
    # Normalize yaa
    text = re.sub("ى", "ي", text)
    
    # Remove Arabic diacritics
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    
    return text


def preprocess_comment(text: str) -> str:
    """
    Complete preprocessing pipeline for a comment.
    
    Args:
        text: Input comment
        
    Returns:
        Preprocessed comment
    """
    text = clean_text(text)
    text = normalize_arabic(text)
    return text


def load_and_preprocess_data(filepath: str) -> pd.DataFrame:
    """
    Load and preprocess the dataset.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        Preprocessed DataFrame
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # Preprocess comments
    df['comment_clean'] = df['comment'].apply(preprocess_comment)
    
    # Remove empty comments
    df = df[df['comment_clean'].str.len() > 0].reset_index(drop=True)
    
    return df


def create_train_val_test_split(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        df: Input DataFrame
        train_size: Proportion for training set
        val_size: Proportion for validation set
        test_size: Proportion for test set
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    from sklearn.model_selection import train_test_split
    
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Sizes must sum to 1"
    
    # First split: train and temp (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(1 - train_size),
        random_state=random_state,
        stratify=df['label']
    )
    
    # Second split: val and test
    val_ratio = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_ratio),
        random_state=random_state,
        stratify=temp_df['label']
    )
    
    return train_df, val_df, test_df
