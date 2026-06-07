import nltk
nltk.download('movie_reviews')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import sys
sys.path.append('.')
from preprocessing import preprocess_text

# ===== Load Dataset =====
print("Loading dataset...")
fileids = movie_reviews.fileids()
reviews = [movie_reviews.raw(fileids=fid) for fid in fileids]
labels = [1 if 'pos' in fid else 0 for fid in fileids]

# ===== Preprocess all reviews =====
print("Preprocessing all reviews...")
preprocessed_reviews = [' '.join(preprocess_text(review)) for review in reviews]

# ===== Feature Extraction =====
print("Extracting features...")

# Bag of Words
bow_vectorizer = CountVectorizer(max_features=5000)
bow_matrix = bow_vectorizer.fit_transform(preprocessed_reviews)

# TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf_vectorizer.fit_transform(preprocessed_reviews)

# ===== Train-Test Split (80% train, 20% test) =====
print("Splitting data into train and test sets...")

X_bow_train, X_bow_test, y_train, y_test = train_test_split(
    bow_matrix, labels, test_size=0.2, random_state=42
)

X_tfidf_train, X_tfidf_test, _, _ = train_test_split(
    tfidf_matrix, labels, test_size=0.2, random_state=42
)

print(f"Training set size: {len(y_train)}")
print(f"Testing set size: {len(y_test)}")

# ===== Train BoW Model =====
print("\n" + "=" * 60)
print("TRAINING MODEL 1: Logistic Regression with BoW")
print("=" * 60)

bow_model = LogisticRegression(max_iter=1000)
bow_model.fit(X_bow_train, y_train)

bow_train_acc = bow_model.score(X_bow_train, y_train)
bow_test_acc = bow_model.score(X_bow_test, y_test)

print(f"BoW Training Accuracy: {bow_train_acc:.4f}")
print(f"BoW Testing Accuracy: {bow_test_acc:.4f}")

# Save BoW model
joblib.dump(bow_model, '../data/bow_model.pkl')
print("BoW model saved to data/bow_model.pkl")

# ===== Train TF-IDF Model =====
print("\n" + "=" * 60)
print("TRAINING MODEL 2: Logistic Regression with TF-IDF")
print("=" * 60)

tfidf_model = LogisticRegression(max_iter=1000)
tfidf_model.fit(X_tfidf_train, y_train)

tfidf_train_acc = tfidf_model.score(X_tfidf_train, y_train)
tfidf_test_acc = tfidf_model.score(X_tfidf_test, y_test)

print(f"TF-IDF Training Accuracy: {tfidf_train_acc:.4f}")
print(f"TF-IDF Testing Accuracy: {tfidf_test_acc:.4f}")

# Save TF-IDF model
joblib.dump(tfidf_model, '../data/tfidf_model.pkl')
print("TF-IDF model saved to data/tfidf_model.pkl")

# ===== Save Vectorizers too =====
joblib.dump(bow_vectorizer, '../data/bow_vectorizer.pkl')
joblib.dump(tfidf_vectorizer, '../data/tfidf_vectorizer.pkl')
print("\nVectorizers saved!")

# ===== Save test data for evaluation =====
joblib.dump(X_bow_test, '../data/X_bow_test.pkl')
joblib.dump(X_tfidf_test, '../data/X_tfidf_test.pkl')
joblib.dump(y_test, '../data/y_test.pkl')
print("Test data saved!")

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETE!")
print("=" * 60)