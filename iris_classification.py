"""
Iris Flower Classification Project
This script demonstrates basic machine learning classification using the Iris dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 70)
print("IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 70)

# ============================================================================
# STEP 1: Load and Explore the Dataset
# ============================================================================
print("\n[STEP 1] Loading and Exploring the Dataset")
print("-" * 70)

# Load the dataset
df = pd.read_csv('Iris.csv')

# Display basic information
print(f"\nDataset Shape: {df.shape}")
print(f"Number of samples: {df.shape[0]}")
print(f"Number of features: {df.shape[1] - 2}")  # Excluding Id and Species

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nBasic Statistics:")
print(df.describe())

print("\nClass Distribution:")
print(df['Species'].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================================
# STEP 2: Data Preprocessing
# ============================================================================
print("\n[STEP 2] Preprocessing the Data")
print("-" * 70)

# Drop the Id column as it's not useful for classification
df = df.drop('Id', axis=1)

# Separate features and target
X = df.drop('Species', axis=1)
y = df['Species']

print(f"\nFeatures (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")
print(f"\nFeature columns: {list(X.columns)}")
print(f"Target classes: {y.unique()}")

# ============================================================================
# STEP 3: Split the Data
# ============================================================================
print("\n[STEP 3] Splitting Data into Training and Testing Sets")
print("-" * 70)

# Split data: 70% training, 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print(f"\nTraining set class distribution:")
print(y_train.value_counts())
print(f"\nTesting set class distribution:")
print(y_test.value_counts())

# ============================================================================
# STEP 4: Train Multiple Classification Models
# ============================================================================
print("\n[STEP 4] Training Multiple Classification Models")
print("-" * 70)

# Define models to compare
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Support Vector Machine': SVC(kernel='rbf', random_state=42),
    'Naive Bayes': GaussianNB()
}

# Store results
results = {}

print("\nTraining models...")
for name, model in models.items():
    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)

    results[name] = {
        'model': model,
        'predictions': y_pred,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }

    print(f"\n{name}:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  Cross-Validation Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ============================================================================
# STEP 5: Evaluate the Best Model
# ============================================================================
print("\n[STEP 5] Detailed Evaluation of Best Model")
print("-" * 70)

# Find the best model based on accuracy
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_model_info = results[best_model_name]

print(f"\nBest Model: {best_model_name}")
print(f"Accuracy: {best_model_info['accuracy']:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, best_model_info['predictions']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, best_model_info['predictions'])
print(cm)

# ============================================================================
# STEP 6: Create Visualizations
# ============================================================================
print("\n[STEP 6] Creating Visualizations")
print("-" * 70)

# Create a figure with multiple subplots
fig = plt.figure(figsize=(16, 12))

# 1. Pairplot-like scatter plots
print("\nGenerating feature distribution plots...")
features = list(X.columns)
for i in range(len(features)):
    for j in range(i+1, len(features)):
        plt.figure(figsize=(8, 6))
        for species in df['Species'].unique():
            species_data = df[df['Species'] == species]
            plt.scatter(species_data[features[i]], species_data[features[j]],
                       label=species, alpha=0.6, s=50)
        plt.xlabel(features[i])
        plt.ylabel(features[j])
        plt.title(f'{features[i]} vs {features[j]}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'iris_scatter_{features[i]}_vs_{features[j]}.png', dpi=300, bbox_inches='tight')
        plt.close()

# 2. Model Comparison
plt.figure(figsize=(12, 6))
model_names = list(results.keys())
accuracies = [results[name]['accuracy'] for name in model_names]
colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']

plt.bar(model_names, accuracies, color=colors, alpha=0.7)
plt.xlabel('Model', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
plt.title('Model Comparison - Accuracy Scores', fontsize=14, fontweight='bold')
plt.ylim([0.9, 1.0])
plt.xticks(rotation=45, ha='right')
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.005, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: model_comparison.png")

# 3. Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=sorted(df['Species'].unique()),
            yticklabels=sorted(df['Species'].unique()))
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12, fontweight='bold')
plt.xlabel('Predicted', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: confusion_matrix.png")

# 4. Feature Distribution Boxplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for idx, feature in enumerate(features):
    df.boxplot(column=feature, by='Species', ax=axes[idx])
    axes[idx].set_title(f'{feature} by Species')
    axes[idx].set_xlabel('Species')
    axes[idx].set_ylabel(feature)
    plt.sca(axes[idx])
    plt.xticks(rotation=45)

plt.suptitle('Feature Distributions by Species', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: feature_distributions.png")

# 5. Cross-validation scores comparison
plt.figure(figsize=(12, 6))
cv_means = [results[name]['cv_mean'] for name in model_names]
cv_stds = [results[name]['cv_std'] for name in model_names]

plt.bar(model_names, cv_means, yerr=cv_stds, color=colors, alpha=0.7, capsize=5)
plt.xlabel('Model', fontsize=12, fontweight='bold')
plt.ylabel('Cross-Validation Accuracy', fontsize=12, fontweight='bold')
plt.title('Model Comparison - Cross-Validation Scores (5-Fold)', fontsize=14, fontweight='bold')
plt.ylim([0.9, 1.0])
plt.xticks(rotation=45, ha='right')
for i, v in enumerate(cv_means):
    plt.text(i, v + 0.005, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('cross_validation_scores.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: cross_validation_scores.png")

# ============================================================================
# STEP 7: Summary and Key Insights
# ============================================================================
print("\n[STEP 7] Summary and Key Insights")
print("=" * 70)

print("\nKEY CLASSIFICATION CONCEPTS DEMONSTRATED:")
print("-" * 70)
print("1. Supervised Learning: We trained models using labeled data (species)")
print("2. Train-Test Split: 70-30 split to evaluate generalization")
print("3. Multiple Algorithms: Compared 5 different classification approaches")
print("4. Model Evaluation: Used accuracy, precision, recall, and F1-score")
print("5. Cross-Validation: 5-fold CV to assess model robustness")
print("6. Confusion Matrix: Visualized correct and incorrect predictions")

print("\nMODEL PERFORMANCE SUMMARY:")
print("-" * 70)
for name in model_names:
    print(f"{name:.<30} Accuracy: {results[name]['accuracy']:.4f}")

print(f"\nBest Performing Model: {best_model_name}")
print(f"Test Accuracy: {best_model_info['accuracy']:.4f}")
print(f"This means the model correctly classified {best_model_info['accuracy']*100:.2f}% of test samples")

print("\n" + "=" * 70)
print("CLASSIFICATION PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)
print("\nGenerated Files:")
print("  - model_comparison.png")
print("  - confusion_matrix.png")
print("  - feature_distributions.png")
print("  - cross_validation_scores.png")
print("  - iris_scatter_*.png (feature pair plots)")
