# File for audio ingestion

from ingestion import load_training
import pandas as pd
import numpy as np


spectograms, labels  = load_training()

import sklearn
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Ensures that training and test set can be identified given shuffle, shuffle used to ensure any underlying patterns in audio recording emotion data is negated.
spectograms_train, spectograms_test, labels_train, labels_test = train_test_split(spectograms, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42)



def train_model():
    # intialising Random forrest model and training
    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(spectograms_train, labels_train)

    # fitting trained model with test spectogramsd to gather predicted labels.
    label_pred = rf_model.predict(spectograms_test)

# Test/Accuracy Metrics for random forrest model inclduing accuracy, classification report, and confusion matrix
def metrics(label_test, label_pred):
    test_accuruacy = accuracy_score(label_test, label_pred)
    classification = classification_report(label_test, label_pred)
    confusion = confusion_matrix(label_test, label_pred)

    return test_accuruacy, classification, confusion


# more tbd