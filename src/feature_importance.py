import joblib
import numpy as np
import matplotlib.pyplot as plt

# ===== Load TF-IDF model and vectorizer =====
print("Loading TF-IDF model and vectorizer...")

tfidf_model = joblib.load('../data/tfidf_model.pkl')
tfidf_vectorizer = joblib.load('../data/tfidf_vectorizer.pkl')

# ===== Get feature names and coefficients =====
coefficients = tfidf_model.coef_[0]
feature_names = tfidf_vectorizer.get_feature_names_out()

print(f"Total features: {len(feature_names)}")

# ===== Top 10 Positive Words =====
top_pos_idx = np.argsort(coefficients)[-10:][::-1]

print("\n" + "=" * 60)
print("TOP 10 POSITIVE WORDS (highest coefficients)")
print("=" * 60)
print(f"{'Word':<20} {'Coefficient':<15}")
print("-" * 35)
for idx in top_pos_idx:
    print(f"{feature_names[idx]:<20} {coefficients[idx]:.4f}")

# ===== Top 10 Negative Words =====
top_neg_idx = np.argsort(coefficients)[:10]

print("\n" + "=" * 60)
print("TOP 10 NEGATIVE WORDS (lowest coefficients)")
print("=" * 60)
print(f"{'Word':<20} {'Coefficient':<15}")
print("-" * 35)
for idx in top_neg_idx:
    print(f"{feature_names[idx]:<20} {coefficients[idx]:.4f}")

# ===== Visualizations =====
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Positive Words Chart
pos_words = [feature_names[i] for i in top_pos_idx]
pos_vals = [coefficients[i] for i in top_pos_idx]
axes[0].barh(pos_words[::-1], pos_vals[::-1], color='green')
axes[0].set_title('Top 10 Positive Sentiment Words', fontsize=14)
axes[0].set_xlabel('Coefficient Value')

# Negative Words Chart
neg_words = [feature_names[i] for i in top_neg_idx]
neg_vals = [coefficients[i] for i in top_neg_idx]
axes[1].barh(neg_words[::-1], neg_vals[::-1], color='red')
axes[1].set_title('Top 10 Negative Sentiment Words', fontsize=14)
axes[1].set_xlabel('Coefficient Value')

plt.tight_layout()
plt.savefig('../results/feature_importance.png', bbox_inches='tight')
plt.show()
print("\nFeature importance chart saved to results/feature_importance.png")

# ===== Discussion =====
print("\n" + "=" * 60)
print("DISCUSSION: Why these words are important")
print("=" * 60)
print("""
Positive words jaise "great", "best", "wonderful" high positive
coefficients rakhte hain kyunki ye words mostly positive reviews
mein aate hain. Jab model in words ko dekhta hai toh prediction
positive ki taraf jhukta hai.

Negative words jaise "bad", "worst", "woring" high negative
coefficients rakhte hain kyunki ye words mostly negative reviews
mein aate hain. Jab model in words ko dekhta hai toh prediction
negative ki taraf jhukta hai.

Coefficient ka magnitude (value) batata hai ke word kitna
powerful hai sentiment predict karne mein. Jitna zyada value,
utna zyada impact.
""")

print("Feature Importance Analysis Complete!")