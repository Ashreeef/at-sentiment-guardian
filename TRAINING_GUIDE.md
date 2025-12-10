# Training Guide for Advanced Transformer Model

## Prerequisites

### 1. Install Dependencies
```bash
cd at-sentiment-guardian
pip install -r requirements.txt
```

**Key packages**:
- `torch` - PyTorch for deep learning
- `transformers` - Hugging Face transformers library
- `accelerate` - Faster training
- `scikit-learn` - Evaluation metrics

### 2. Run Preprocessing (if not done yet)
```bash
jupyter notebook notebooks/02_preprocessing.ipynb
```
This creates the required files:
- `data/splits/train.csv`
- `data/splits/val.csv` 
- `data/splits/test.csv`
- `data/processed/metadata.json`

## Training the Transformer Model

### Option 1: Interactive (Jupyter Notebook) - RECOMMENDED
```bash
jupyter notebook notebooks/04_advanced_model.ipynb
```

Then run all cells sequentially. The notebook will:
1. Load preprocessed data
2. Initialize BERT multilingual model (110M parameters)
3. Train for up to 10 epochs with early stopping
4. Evaluate on test set
5. Save model to `models/saved_models/transformer_best.pth`

**Training time**: 
- **CPU**: ~30-45 minutes
- **GPU**: ~5-10 minutes

### Option 2: Python Script (for batch processing)

Create and run a training script:

```python
# train_transformer.py
import sys
sys.path.append('.')

import pandas as pd
import torch
from transformers import AutoTokenizer
from src.models.transformer_classifier import TransformerClassifier, TransformerTrainer
from src.utils.helpers import set_seed, load_metadata
from src.utils.config import *

# Setup
set_seed(RANDOM_SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load data
train_df = pd.read_csv('data/splits/train.csv')
val_df = pd.read_csv('data/splits/val.csv')
test_df = pd.read_csv('data/splits/test.csv')

X_train = train_df['comment_clean'].tolist()
y_train = train_df['label_id'].values
X_val = val_df['comment_clean'].tolist()
y_val = val_df['label_id'].values

# Load metadata
metadata = load_metadata('data/processed/metadata.json')
class_weights = {int(k): v for k, v in metadata['class_weights'].items()}

# Initialize model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = TransformerClassifier(
    model_name=MODEL_NAME,
    num_classes=9,
    dropout=0.3
)

# Train
trainer = TransformerTrainer(model, tokenizer, device, class_weights)

train_loader = trainer.create_data_loader(X_train, y_train, BATCH_SIZE, MAX_LENGTH, True)
val_loader = trainer.create_data_loader(X_val, y_val, BATCH_SIZE, MAX_LENGTH, False)

history = trainer.train(
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=WARMUP_STEPS,
    patience=3
)

# Save
trainer.save_model('models/saved_models/transformer_best.pth')
tokenizer.save_pretrained('models/saved_models/tokenizer')

print("✅ Training complete!")
```

Run it:
```bash
python train_transformer.py
```

## Hyperparameters

Current configuration in `src/utils/config.py`:

```python
MODEL_NAME = "bert-base-multilingual-cased"
MAX_LENGTH = 128        # Max tokens per comment
BATCH_SIZE = 16         # Adjust based on GPU memory
LEARNING_RATE = 2e-5    # Standard for BERT fine-tuning
NUM_EPOCHS = 10         # With early stopping
WARMUP_STEPS = 100      # Learning rate warmup
```

### Tuning Tips:

**If GPU memory issues**:
- Reduce `BATCH_SIZE` to 8 or 4
- Reduce `MAX_LENGTH` to 64

**If underfitting (low train accuracy)**:
- Increase `NUM_EPOCHS` to 15
- Increase `LEARNING_RATE` to 3e-5
- Reduce `DROPOUT` to 0.2

**If overfitting (train >> val accuracy)**:
- Increase `DROPOUT` to 0.4
- Add weight decay: `weight_decay=0.01` in optimizer
- Use data augmentation (already implemented)

## Expected Results

### Baseline (Linear SVM): F1 = 0.49

### Transformer (Expected):
- **F1 (Weighted)**: 0.75-0.85
- **F1 (Macro)**: 0.70-0.80
- **Accuracy**: 0.76-0.86

### Improvement: **+53-73%** over baseline

## Troubleshooting

### Issue: Out of Memory (OOM)
**Solution**: Reduce `BATCH_SIZE` or `MAX_LENGTH`

### Issue: Very slow on CPU
**Solution**: 
- Use smaller model: `distilbert-base-multilingual-cased` (66M params)
- Or reduce `NUM_EPOCHS` to 5 for quick testing

### Issue: Model not improving
**Check**:
- Data preprocessing ran correctly?
- Class weights loaded properly?
- Learning rate not too high/low?

### Issue: Poor performance on minority classes
**Solution**:
- Use data augmentation: `src/data/augmentation.py`
- Increase class weights further
- Try focal loss instead of cross-entropy

## Model Output

After training, you'll have:
```
models/saved_models/
├── transformer_best.pth      # Model weights (~450MB)
└── tokenizer/                # Tokenizer files
    ├── config.json
    ├── tokenizer_config.json
    └── vocab.txt
```

## Testing Inference

Quick test in Python:

```python
from transformers import AutoTokenizer
import torch
from src.models.transformer_classifier import TransformerClassifier

# Load
tokenizer = AutoTokenizer.from_pretrained('models/saved_models/tokenizer')
model = TransformerClassifier(num_classes=9)
checkpoint = torch.load('models/saved_models/transformer_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Predict
text = "عندي مشكلة في الإنترنت منقطع"
inputs = tokenizer(text, return_tensors='pt', max_length=128, padding='max_length', truncation=True)

with torch.no_grad():
    logits = model(inputs['input_ids'], inputs['attention_mask'])
    pred = torch.argmax(logits, dim=1).item()

print(f"Predicted class: {pred}")
```

## Next Steps After Training

1. **Evaluate** on test set (done in notebook)
2. **Compare** with baseline (F1 improvement)
3. **Deploy** to FastAPI backend (Phase 5)
4. **Integrate** with dashboard (Phase 6)

---

**Ready to train!** 🚀
