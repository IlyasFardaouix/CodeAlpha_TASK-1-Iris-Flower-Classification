# CodeAlpha Task 1: Iris Flower Classification

## Objective
Build a machine learning classification pipeline to classify Iris flower species using supervised learning.

## Project Files
- `Iris.csv`: Dataset used for training and evaluation.
- `iris_classification.py`: Full analysis script (EDA, preprocessing, model training, evaluation, and visualizations).
- `requirements.txt`: Python dependencies.

## Models Compared
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Support Vector Machine
- Naive Bayes

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- 5-fold Cross Validation
- Confusion Matrix

## How to Run
```bash
python -m pip install -r requirements.txt
python iris_classification.py
```

## Outputs
The script generates:
- `model_comparison.png`
- `confusion_matrix.png`
- `feature_distributions.png`
- `cross_validation_scores.png`
- multiple `iris_scatter_*.png` charts

## Notes
- The script performs a 70/30 stratified train-test split.
- Best model is selected using test-set accuracy.
