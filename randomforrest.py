# File for audio ingestion

from ingestion import load_training
import numpy as np


spectograms, labels  = load_training()

import sklearn
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    spectograms, labels  = load_training()
    print(f"Loaded {len(spectograms)} recordings and {len(labels)} labels")

    for s in spectograms:
        X = np.stack([np.concatenate([s.mean(axis=1), s.std(axis=1)])])

    X_train, X_test, y_train, y_test = train_test_split(spectograms, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42)

    param_grid = {
    "n_estimators": [100, 200, 400],
    "max_depth": [8, 16, None],
    "max_features": ["sqrt", 0.5, 1.0],
    "min_samples_leaf": [1, 3, 5],
    "bootstrap": [True, False],
    "criterion": ["gini", "entropy", "log_loss"],
    }

    search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        scoring="accuracy",
        cv=5,
        n_jobs=-1,
    )

    search.fit(X_train, y_train)

    print("Best parameters:", search.best_params_)
    print(f"Cross-validation accuracy: {search.best_score_:.1%}")
    print(f"Held-out test accuracy: {search.score(X_test, y_test):.1%}")
    print(classification_report(y_test, search.predict(X_test), zero_division=0))

if __name__ == "__main__":
    main()
