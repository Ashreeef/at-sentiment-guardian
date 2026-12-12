# AT Sentiment Guardian

Classification of Algérie Télécom customer comments written in Algerian Darija, Arabic and French.
Each comment gets a category (outage, slow service, fibre rollout, My Idoom account, question, praise…)
and an urgency level, so that urgent complaints can be found quickly.

🏆 **3rd place at the FORSA Hackathon** (organized with Algérie Télécom, 60+ teams).

## Results

Baseline models compared on the validation set (`notebooks/03_baseline_model.ipynb`):

| Model (TF-IDF, 1-2 grams) | Val accuracy | Val F1 (weighted) | Val F1 (macro) |
|---|---|---|---|
| **Linear SVM** | **0.48** | **0.49** | 0.45 |
| Logistic Regression | 0.45 | 0.46 | 0.47 |
| Naive Bayes | 0.39 | 0.32 | 0.22 |
| Random Forest | 0.36 | 0.34 | 0.30 |

Best model on the test set (Linear SVM): **accuracy 0.46, F1 weighted 0.45, F1 macro 0.37**.

The scores are limited by the size of the dataset (447 comments after cleaning, 8 classes, 7:1 class
imbalance) and by heavy code-switching between Darija, Arabic and French. A fine-tuned multilingual
transformer (`bert-base-multilingual-cased`) is implemented in `src/models/transformer_classifier.py`
and `notebooks/04_advanced_model.ipynb`, but it has not been trained and evaluated yet.

## Dataset

| File | Rows | Content |
|---|---|---|
| `data/at_youtube_comments_clean.csv` | 531 | YouTube comments with date, category and urgency |
| `data/at_instagram_comments_clean.csv` | 1,655 | Instagram comments with category and urgency (not used for training yet) |
| `data/processed/comments_processed.csv` | 447 | Cleaned YouTube comments used for training |
| `data/splits/` | 312 / 67 / 68 | Train / validation / test splits |

Categories: `pannes_coupures` (outages), `retard_service` (delays), `reclamation_service` (complaints),
`deploiement_ffth` (fibre rollout), `espace_client_my_idoom` (customer account), `questions_inquiries`,
`suggestion_feedback`, `message_positifs_remerciements` (praise), `commentaire_agressifs_hors_sujet`
(aggressive or off-topic). Label and urgency mappings are in `data/processed/metadata.json`.

The comments were provided for the hackathon and contain no usernames.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order:

1. `01_eda.ipynb`: exploration of the comments and labels
2. `02_preprocessing.ipynb`: text cleaning, label encoding, stratified splits
3. `03_baseline_model.ipynb`: TF-IDF baselines and evaluation
4. `04_advanced_model.ipynb`: multilingual BERT fine-tuning (a GPU is recommended)

## Project structure

```
at-sentiment-guardian/
├── data/
│   ├── processed/        # cleaned dataset and label metadata
│   └── splits/           # train / val / test
├── notebooks/            # 01 to 04, in order
└── src/
    ├── data/             # preprocessing and augmentation
    ├── models/           # TF-IDF baselines and transformer classifier
    ├── evaluation/       # metrics
    └── utils/            # config and helpers
```

More detail: [EDA_INSIGHTS.md](EDA_INSIGHTS.md), [BASELINE_RESULTS.md](BASELINE_RESULTS.md),
[TRAINING_GUIDE.md](TRAINING_GUIDE.md).

## Tech stack

Python · scikit-learn · PyTorch · Hugging Face Transformers · pandas · Matplotlib

## License

MIT. See [LICENSE](LICENSE).
