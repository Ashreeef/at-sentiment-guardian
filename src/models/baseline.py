"""Baseline models using traditional ML approaches."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import joblib
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class BaselineClassifier:
    """
    Baseline text classifier using TF-IDF + traditional ML.
    """
    
    def __init__(
        self,
        model_type: str = 'logistic',
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        class_weights: Dict[int, float] = None
    ):
        """
        Initialize baseline classifier.
        
        Args:
            model_type: Type of classifier ('logistic', 'svm', 'nb', 'rf')
            max_features: Maximum number of TF-IDF features
            ngram_range: N-gram range for TF-IDF
            class_weights: Class weights for imbalanced data
        """
        self.model_type = model_type
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.class_weights = class_weights
        self.pipeline = None
        
    def _create_classifier(self):
        """Create classifier based on model type."""
        if self.model_type == 'logistic':
            return LogisticRegression(
                max_iter=1000,
                class_weight=self.class_weights,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'svm':
            return LinearSVC(
                max_iter=5000,
                class_weight=self.class_weights,
                random_state=42
            )
        elif self.model_type == 'nb':
            return MultinomialNB()
        elif self.model_type == 'rf':
            return RandomForestClassifier(
                n_estimators=100,
                class_weight=self.class_weights,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def build(self):
        """Build the pipeline."""
        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            min_df=2
        )
        
        classifier = self._create_classifier()
        
        self.pipeline = Pipeline([
            ('tfidf', vectorizer),
            ('classifier', classifier)
        ])
        
        return self
    
    def fit(self, X_train: pd.Series, y_train: np.ndarray):
        """
        Train the model.
        
        Args:
            X_train: Training texts
            y_train: Training labels
        """
        if self.pipeline is None:
            self.build()
        
        self.pipeline.fit(X_train, y_train)
        return self
    
    def predict(self, X: pd.Series) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input texts
            
        Returns:
            Predicted labels
        """
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: pd.Series) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Input texts
            
        Returns:
            Prediction probabilities
        """
        if hasattr(self.pipeline.named_steps['classifier'], 'predict_proba'):
            return self.pipeline.named_steps['classifier'].predict_proba(
                self.pipeline.named_steps['tfidf'].transform(X)
            )
        else:
            # For models without predict_proba (like SVM)
            return None
    
    def cross_validate(
        self,
        X: pd.Series,
        y: np.ndarray,
        cv: int = 5
    ) -> Dict[str, Any]:
        """
        Perform cross-validation.
        
        Args:
            X: Input texts
            y: Labels
            cv: Number of folds
            
        Returns:
            Cross-validation results
        """
        if self.pipeline is None:
            self.build()
        
        scores = cross_val_score(
            self.pipeline,
            X,
            y,
            cv=cv,
            scoring='f1_weighted',
            n_jobs=-1
        )
        
        return {
            'mean': scores.mean(),
            'std': scores.std(),
            'scores': scores
        }
    
    def save(self, path: str):
        """Save the model."""
        joblib.dump(self.pipeline, path)
        print(f"Model saved to: {path}")
    
    def load(self, path: str):
        """Load the model."""
        self.pipeline = joblib.load(path)
        print(f"Model loaded from: {path}")
        return self
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, np.ndarray]:
        """
        Get top features for each class (for Logistic Regression).
        
        Args:
            top_n: Number of top features per class
            
        Returns:
            Dictionary of top features per class
        """
        if self.model_type != 'logistic':
            print("Feature importance only available for logistic regression")
            return {}
        
        vectorizer = self.pipeline.named_steps['tfidf']
        classifier = self.pipeline.named_steps['classifier']
        
        feature_names = np.array(vectorizer.get_feature_names_out())
        
        top_features = {}
        for i, coef in enumerate(classifier.coef_):
            top_indices = np.argsort(coef)[-top_n:][::-1]
            top_features[f'class_{i}'] = feature_names[top_indices]
        
        return top_features
