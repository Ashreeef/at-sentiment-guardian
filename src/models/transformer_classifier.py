"""Transformer-based classifier using pre-trained multilingual models."""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class CommentDataset(Dataset):
    """Dataset for comment classification."""
    
    def __init__(
        self,
        texts: List[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int = 128
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class TransformerClassifier(nn.Module):
    """Transformer-based classifier for multi-class classification."""
    
    def __init__(
        self,
        model_name: str = 'bert-base-multilingual-cased',
        num_classes: int = 9,
        dropout: float = 0.3
    ):
        super(TransformerClassifier, self).__init__()
        
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name, config=self.config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits


class TransformerTrainer:
    """Trainer for transformer-based classifier."""
    
    def __init__(
        self,
        model: TransformerClassifier,
        tokenizer,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        class_weights: Optional[Dict[int, float]] = None
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.class_weights = class_weights
        
        if class_weights:
            weights = torch.tensor(
                [class_weights[i] for i in range(len(class_weights))],
                dtype=torch.float
            ).to(device)
            self.criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            self.criterion = nn.CrossEntropyLoss()
    
    def create_data_loader(
        self,
        texts: List[str],
        labels: np.ndarray,
        batch_size: int = 16,
        max_length: int = 128,
        shuffle: bool = True
    ) -> DataLoader:
        """Create data loader."""
        dataset = CommentDataset(
            texts=texts,
            labels=labels,
            tokenizer=self.tokenizer,
            max_length=max_length
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0
        )
    
    def train_epoch(
        self,
        data_loader: DataLoader,
        optimizer,
        scheduler
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        
        progress_bar = tqdm(data_loader, desc='Training')
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            logits = self.model(input_ids, attention_mask)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            # Metrics
            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels).item()
            total_loss += loss.item()
            total_samples += labels.size(0)
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(data_loader), correct_predictions / total_samples
    
    def eval_epoch(
        self,
        data_loader: DataLoader
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """Evaluate for one epoch."""
        self.model.eval()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Evaluating'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels)
                
                _, preds = torch.max(logits, dim=1)
                correct_predictions += torch.sum(preds == labels).item()
                total_loss += loss.item()
                total_samples += labels.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return (
            total_loss / len(data_loader),
            correct_predictions / total_samples,
            np.array(all_preds),
            np.array(all_labels)
        )
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        learning_rate: float = 2e-5,
        warmup_steps: int = 100,
        patience: int = 3
    ) -> Dict:
        """Train the model."""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f\"\\nEpoch {epoch + 1}/{epochs}\")\n            print(\"-\" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, scheduler)
            print(f\"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}\")\n            
            # Validate
            val_loss, val_acc, _, _ = self.eval_epoch(val_loader)
            print(f\"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}\")\n            
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                print(f\"✓ New best validation accuracy: {val_acc:.4f}\")\n            else:
                patience_counter += 1
                print(f\"No improvement ({patience_counter}/{patience})\")\n                
                if patience_counter >= patience:
                    print(f\"\\nEarly stopping triggered after epoch {epoch + 1}\")\n                    break
        
        return history
    
    def predict(
        self,
        data_loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions."""
        self.model.eval()
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Predicting'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=1)
                _, preds = torch.max(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        return np.array(all_preds), np.array(all_probs)
    
    def save_model(self, path: str):
        """Save model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.model.config
        }, path)
        print(f\"Model saved to: {path}\")\n    
    def load_model(self, path: str):
        \"\"\"Load model.\"\"\"
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        print(f\"Model loaded from: {path}\")\n        return self
