"""Data augmentation techniques for text data."""

import random
import re
from typing import List
import pandas as pd

def synonym_replacement_arabic(text: str, n: int = 2) -> str:
    """
    Replace n words with Arabic synonyms.
    Simple implementation using common word replacements.
    
    Args:
        text: Input text
        n: Number of words to replace
        
    Returns:
        Augmented text
    """
    # Common Arabic word synonyms for telecom context
    synonyms = {
        'مشكل': ['مشكلة', 'عطل', 'خلل'],
        'الانترنت': ['النت', 'الاتصال', 'الشبكة'],
        'سرعة': ['تدفق', 'سرعه'],
        'ضعيف': ['بطيء', 'ضعيفة'],
        'قوي': ['سريع', 'مليح'],
        'عندي': ['عندي', 'راني عندي'],
        'شكرا': ['بارك الله فيك', 'يعطيك الصحة'],
        'سؤال': ['استفسار', 'سئال'],
        'خدمة': ['سيرفيس', 'الخدمة']
    }
    
    words = text.split()
    replaced_count = 0
    
    for i, word in enumerate(words):
        if replaced_count >= n:
            break
        
        # Check if word or its cleaned version is in synonyms
        clean_word = re.sub(r'[^\w\s]', '', word)
        if clean_word in synonyms and random.random() < 0.5:
            words[i] = random.choice(synonyms[clean_word])
            replaced_count += 1
    
    return ' '.join(words)


def random_insertion(text: str, n: int = 1) -> str:
    """
    Randomly insert n words into the text.
    
    Args:
        text: Input text
        n: Number of insertions
        
    Returns:
        Augmented text
    """
    words = text.split()
    if len(words) == 0:
        return text
    
    # Common filler words/expressions in Algerian dialect
    fillers = [
        'والله', 'يعني', 'بصح', 'كيما', 'غير', 'برك',
        'راني', 'والو', 'كامل', 'بزاف'
    ]
    
    for _ in range(n):
        if len(words) == 0:
            break
        insert_pos = random.randint(0, len(words))
        words.insert(insert_pos, random.choice(fillers))
    
    return ' '.join(words)


def random_swap(text: str, n: int = 2) -> str:
    """
    Randomly swap n pairs of words.
    
    Args:
        text: Input text
        n: Number of swaps
        
    Returns:
        Augmented text
    """
    words = text.split()
    if len(words) < 2:
        return text
    
    for _ in range(n):
        idx1, idx2 = random.sample(range(len(words)), 2)
        words[idx1], words[idx2] = words[idx2], words[idx1]
    
    return ' '.join(words)


def random_deletion(text: str, p: float = 0.1) -> str:
    """
    Randomly delete words with probability p.
    
    Args:
        text: Input text
        p: Probability of deleting each word
        
    Returns:
        Augmented text
    """
    words = text.split()
    if len(words) == 1:
        return text
    
    new_words = [word for word in words if random.random() > p]
    
    # If all words deleted, return original
    if len(new_words) == 0:
        return text
    
    return ' '.join(new_words)


def augment_text(text: str, method: str = 'all', num_aug: int = 1) -> List[str]:
    """
    Apply data augmentation to a text.
    
    Args:
        text: Input text
        method: Augmentation method ('synonym', 'insert', 'swap', 'delete', 'all')
        num_aug: Number of augmented versions to generate
        
    Returns:
        List of augmented texts
    """
    augmented_texts = []
    
    methods = {
        'synonym': synonym_replacement_arabic,
        'insert': random_insertion,
        'swap': random_swap,
        'delete': random_deletion
    }
    
    for _ in range(num_aug):
        new_text = text
        
        if method == 'all':
            # Apply random combination of methods
            selected_methods = random.sample(list(methods.keys()), k=random.randint(1, 3))
            for m in selected_methods:
                new_text = methods[m](new_text)
        elif method in methods:
            new_text = methods[method](text)
        else:
            new_text = text
        
        augmented_texts.append(new_text)
    
    return augmented_texts


def oversample_minority_classes(
    df: pd.DataFrame,
    target_col: str = 'label',
    min_samples: int = 50,
    augment: bool = True
) -> pd.DataFrame:
    """
    Oversample minority classes to have at least min_samples.
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        min_samples: Minimum number of samples per class
        augment: Whether to use data augmentation (True) or simple duplication (False)
        
    Returns:
        Oversampled DataFrame
    """
    class_counts = df[target_col].value_counts()
    minority_classes = class_counts[class_counts < min_samples].index
    
    if len(minority_classes) == 0:
        print("No minority classes to oversample.")
        return df
    
    augmented_data = []
    
    for class_label in minority_classes:
        class_df = df[df[target_col] == class_label]
        current_count = len(class_df)
        needed = min_samples - current_count
        
        print(f"Oversampling '{class_label}': {current_count} → {min_samples} (+{needed})")
        
        # Randomly sample with replacement
        sampled = class_df.sample(n=needed, replace=True, random_state=42)
        
        if augment and 'comment_clean' in sampled.columns:
            # Apply augmentation to sampled instances
            sampled = sampled.copy()
            sampled['comment_clean'] = sampled['comment_clean'].apply(
                lambda x: augment_text(x, method='all', num_aug=1)[0]
            )
        
        augmented_data.append(sampled)
    
    # Combine original data with augmented data
    if augmented_data:
        result = pd.concat([df] + augmented_data, ignore_index=True)
        print(f"\nOriginal size: {len(df)} → Augmented size: {len(result)}")
        return result
    
    return df
