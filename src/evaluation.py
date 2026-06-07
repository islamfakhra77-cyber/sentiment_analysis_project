import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ===== Load saved models and test data =====
print("Loading saved models and test data...")

bow_model = joblib.load('../data/bow_model.pkl')
tfidf_model = joblib.load('../data/tfidf_model.pkl')
X_bow_test = joblib.load('../data/X_bow_test.pkl')
X_tfidf_test = joblib.load('../data/X_tfidf_test.pkl')
y_test = joblib.load('../data/y_test.pkl')

# ===== Make Predictions =====
print("Making predictions...")

bow_preds = bow_model.predict(X_bow_test)
tfidf_preds = tfidf_model.predict(X_tfidf_test)

# ===== Calculate Metrics =====
print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

# BoW Metrics
bow_accuracy = accuracy_score(y_test, bow_preds)
bow_precision = precision_score(y_test, bow_preds)
bow_recall = recall_score(y_test, bow_preds)
bow_f1 = f1_score(y_test, bow_preds)

# TF-IDF Metrics
tfidf_accuracy = accuracy_score(y_test, tfidf_preds)
tfidf_precision = precision_score(y_test, tfidf_preds)
tfidf_recall = recall_score(y_test, tfidf_preds)
tfidf_f1 = f1_score(y_test, tfidf_preds)

# ===== Comparison Table =====
print(f"\n{'Metric':<15} {'BoW':<15} {'TF-IDF':<15}")
print("-" * 45)
print(f"{'Accuracy':<15} {bow_accuracy:.4f}         {tfidf_accuracy:.4f}")
print(f"{'Precision':<15} {bow_precision:.4f}         {tfidf_precision:.4f}")
print(f"{'Recall':<15} {bow_recall:.4f}         {tfidf_recall:.4f}")
print(f"{'F1 Score':<15} {bow_f1:.4f}         {tfidf_f1:.4f}")

# ===== Confusion Matrices =====
bow_cm = confusion_matrix(y_test, bow_preds)
tfidf_cm = confusion_matrix(y_test, tfidf_preds)

print("\n" + "=" * 60)
print("BoW Confusion Matrix:")
print("=" * 60)
print(bow_cm)
print("\n  Predicted    Neg  Pos")
print(f"  Actual Neg   {bow_cm[0][0]:<5} {bow_cm[0][1]:<5}")
print(f"  Actual Pos   {bow_cm[1][0]:<5} {bow_cm[1][1]:<5}")

print("\n" + "=" * 60)
print("TF-IDF Confusion Matrix:")
print("=" * 60)
print(tfidf_cm)
print("\n  Predicted    Neg  Pos")
print(f"  Actual Neg   {tfidf_cm[0][0]:<5} {tfidf_cm[0][1]:<5}")
print(f"  Actual Pos   {tfidf_cm[1][0]:<5} {tfidf_cm[1][1]:<5}")

# ===== Visualize Confusion Matrices =====
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# BoW Confusion Matrix
sns.heatmap(bow_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
axes[0].set_title('BoW Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# TF-IDF Confusion Matrix
sns.heatmap(tfidf_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
axes[1].set_title('TF-IDF Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('../results/confusion_matrices.png', bbox_inches='tight')
plt.show()
print("\nConfusion matrices saved to results/confusion_matrices.png")

# ===== Metrics Bar Chart =====
fig, ax = plt.subplots(figsize=(8, 5))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
bow_values = [bow_accuracy, bow_precision, bow_recall, bow_f1]
tfidf_values = [tfidf_accuracy, tfidf_precision, tfidf_recall, tfidf_f1]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax.bar(x - width/2, bow_values, width, label='BoW', color='steelblue')
bars2 = ax.bar(x + width/2, tfidf_values, width, label='TF-IDF', color='forestgreen')

ax.set_ylabel('Score')
ax.set_title('BoW vs TF-IDF Model Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend(loc='best')
ax.set_ylim(0.7, 0.9)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

plt.tight_layout()
plt.savefig('../results/metrics_comparison.png', bbox_inches='tight')
plt.show()
print("Metrics comparison chart saved to results/metrics_comparison.png")

print("\n" + "=" * 60)
print("EVALUATION COMPLETE!")
print("=" * 60)