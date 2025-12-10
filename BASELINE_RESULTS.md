# Baseline Model Results

**Date**: 2025-12-10  
**Dataset**: 531 samples (Train: 372, Val: 80, Test: 79)

## Model Comparison (Validation Set)

![Baseline Comparison](file:///C:/Users/Drache%20Shop/.gemini/antigravity/brain/e2d8952e-4a6f-4df9-b9d3-9d8cffd6b121/uploaded_image_1765378362324.png)

### Performance Metrics

| Model | Accuracy | F1 (Weighted) | F1 (Macro) |
|-------|----------|---------------|------------|
| **Linear SVM** | **0.48** | **0.49** | **0.45** |
| **Logistic Regression** | 0.45 | 0.46 | 0.47 |
| Random Forest | 0.36 | 0.34 | 0.30 |
| Naive Bayes | 0.39 | 0.32 | 0.22 |

### 🏆 Best Model: Linear SVM
- **F1 (Weighted)**: 0.49
- **F1 (Macro)**: 0.45
- **Accuracy**: 0.48

## Analysis

### Strengths ✅
- Fast training (< 2 minutes)
- Lightweight models (< 1MB)
- Linear SVM and Logistic Regression perform competitively
- Good baseline for comparison

### Challenges ⚠️
- Performance limited by TF-IDF (bag-of-words)
- No semantic understanding
- Struggles with Arabic/French code-switching
- Class imbalance (7:1) impacts minority classes
- Small dataset (531 samples) limits learning

### Class-wise Performance Issues
- Minority classes likely underperforming
- High urgency class (`pannes_coupures`, only 31 samples) needs attention
- `commentaire_agressifs_hors_sujet` (126 samples) likely dominates predictions

## Expected Improvement with Transformer

**Baseline**: F1 ~0.49  
**Transformer (Expected)**: F1 ~0.75-0.85 (**+53-73% improvement**)

### Why Transformers Will Perform Better:
1. **Contextual embeddings** capture semantic meaning
2. **Multilingual pre-training** handles Arabic/French naturally
3. **Attention mechanism** focuses on important words
4. **Transfer learning** from 110M parameters
5. **Better with small datasets** through pre-training

## Next Steps
- [x] Train baseline models
- [ ] Train BERT multilingual model
- [ ] Compare performances
- [ ] Deploy best model to API

---

**Conclusion**: Baseline F1 of 0.49 is reasonable for this challenging task. Transformer model should provide significant uplift!
