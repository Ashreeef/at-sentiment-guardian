# Exploratory Data Analysis - Key Insights

## Dataset Overview
- **Total Samples**: 531 comments
- **Features**: comment, date, day_of_week, label, urgency
- **Classes**: 9 (actually had 10 due to whitespace issue - fixed in preprocessing)
- **Urgency Levels**: 6 levels
- **No missing values**: ✅

## 1. Class Distribution

![Class Distribution Bar](file:///C:/Users/Drache%20Shop/.gemini/antigravity/brain/e2d8952e-4a6f-4df9-b9d3-9d8cffd6b121/uploaded_image_0_1765361121907.png)

![Class Distribution Pie](file:///C:/Users/Drache%20Shop/.gemini/antigravity/brain/e2d8952e-4a6f-4df9-b9d3-9d8cffd6b121/uploaded_image_1_1765361121907.png)

### Findings:
- **Highly Imbalanced Classes**:
  - Most common: `commentaire_agressifs_hors_sujet` (126 samples, 23.7%)
  - Least common: `retard_service` (18 samples, 3.4%)
  - **Imbalance ratio**: ~7:1

### Class Breakdown:
1. `commentaire_agressifs_hors_sujet`: 126 (23.7%)
2. `questions_inquiries`: 95 (18.1%)
3. `recalamtion_service`: 78 (14.7%)
4. `message_positifs_remerciements`: 65 (12.2%)
5. `deploiement_ffth`: 40 (7.53%)
6. `suggestion_feedback`: 39 (7.34%)
7. `espace_client_my_idoom`: 38 (7.16%)
8. `pannes_coupures`: 31 (5.84%)
9. `retard_service`: 18 (3.39%)

## 2. Urgency Distribution

### Findings:
- **Severe Imbalance in Urgency**:
  - `aucune` (no urgency): 230 samples (43.3%) 
  - `moyenne` (average): 18 samples (3.4%)
  - `high` (critical): 31 samples (5.8%)

### Urgency Breakdown:
- `aucune`: 230 (43.3%)
- `low`: 96 (18.1%)
- `low-mid`: 78 (14.7%)
- `mid`: 78 (14.7%)
- `high`: 31 (5.8%)
- `moyenne`: 18 (3.4%)

### ⚠️ Critical Issue:
**Only 5.8% of comments are marked as "high" urgency**, which are the most critical for support teams. Our model must be excellent at detecting these!

## 3. Text Characteristics

### Length Statistics:
- **Average word count**: ~25 words
- **Median**: ~20 words
- **Most comments are short**: < 50 words
- **Distribution**: Right-skewed (few very long comments)

### Implications:
✅ Good for transformer models (won't need very long context windows)
✅ Can use MAX_LENGTH=128 tokens comfortably

## 4. Cross-Tabulation: Class vs Urgency

```
urgency                        aucune  high  low  low-mid  mid  moyenne
label                                                                   
commentaire_agressifs_hors_sujet  126     0    0        0    0        0
deploiement_ffth                    0     0    0       40    0        0
espace_client_my_idoom              0     0    0       38    0        0
message_positifs_remerciements     65     0    0        0    0        0
pannes_coupures                     0    31    0        0    0        0
questions_inquiries                 0     0   96        0    0        0
recalamtion_service                 0     1    0        0   76        1
retard_service                      0     0    0        0    0       18
suggestion_feedback                39     0    0        0    0        0
```

### Finding:
**Perfect mapping**: Each class has exactly ONE urgency level (except `recalamtion_service` which has some variation).

This means **urgency is DETERMINISTIC** based on class! We might not need to predict it separately - just use a lookup table after classification.

## 5. Data Quality Issues

### Fixed:
- ❌ Found whitespace issue: ` questions_inquiries` (with leading space)
- ✅ Will fix in preprocessing by stripping labels

### No Issues:
- ✅ No missing values
- ✅ Minimal duplicates
- ✅ Reasonable text lengths

## 6. Modeling Recommendations

Based on these insights, here's our strategy:

### 1. **Handling Class Imbalance** ⚖️
- Use **class weights** during training
- Consider **oversampling** minority classes (SMOTE, or simple duplication)
- Monitor **per-class F1 scores**, not just overall accuracy

### 2. **Model Architecture** 🧠
- Use **pre-trained multilingual models**: `bert-base-multilingual-cased` or `xlm-roberta-base`
- Fine-tune on our small dataset (531 samples)
- **Single-task**: Classify into 9 classes
- **Urgency**: Use lookup table (deterministic mapping)

### 3. **Data Augmentation** 🔄
With only 531 samples:
- Back-translation (Arabic ⟷ English ⟷ French)
- Synonym replacement
- Random insertion/deletion
- **Target minority classes** especially

### 4. **Evaluation Strategy** 📊
- Use **stratified k-fold cross-validation** (5-fold)
- Primary metrics:
  - **F1-score (weighted)** for overall performance
  - **F1-score per class** to catch underperforming classes
  - **Confusion matrix** to identify misclassifications
- **Special attention to `high` urgency** (only 31 samples!)

### 5. **Critical Classes to Monitor** 🚨
- `pannes_coupures` (31 samples, HIGH urgency) - critical failures
- `retard_service` (18 samples, MOYENNE urgency) - service delays
- These are underrepresented but very important!

## Next Steps

✅ **Phase 1: Setup** - Complete  
🔄 **Phase 2: Preprocessing** - In Progress  
- Fix label whitespace issue
- Apply text cleaning
- Create train/val/test splits (stratified)
- Compute class weights
- Save processed data

⏭️ **Phase 3: Modeling** - Next
- Baseline: TF-IDF + Logistic Regression
- Advanced: Fine-tuned BERT multilingual
- Evaluate and compare

---

**Generated**: 2025-12-10
