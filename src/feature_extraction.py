import nltk
nltk.download('movie_reviews')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import sys
sys.path.append('.')
from preprocessing import preprocess_text

# ===== Load Dataset =====
print("Loading dataset...")
fileids = movie_reviews.fileids()
reviews = [movie_reviews.raw(fileids=fid) for fid in fileids]
labels = [1 if 'pos' in fid else 0 for fid in fileids]

# ===== Preprocess all reviews =====
print("Preprocessing all reviews (this may take a minute)...")
preprocessed_reviews = [' '.join(preprocess_text(review)) for review in reviews]

print(f"Total reviews preprocessed: {len(preprocessed_reviews)}")

# ============================================
# PART A: BAG OF WORDS
# ============================================
print("\n" + "=" * 60)
print("PART A: BAG OF WORDS (BoW)")
print("=" * 60)

bow_vectorizer = CountVectorizer(max_features=5000)
bow_matrix = bow_vectorizer.fit_transform(preprocessed_reviews)

print(f"Vocabulary Size: {len(bow_vectorizer.vocabulary_)}")
print(f"\nSample Vocabulary (first 20 words):")
sample_vocab = list(bow_vectorizer.vocabulary_.keys())[:20]
print(sample_vocab)
print(f"\nFeature Matrix Dimensions: {bow_matrix.shape}")
print(f"  (rows = reviews, columns = features/words)")

# ============================================
# PART B: TF-IDF
# ============================================
print("\n" + "=" * 60)
print("PART B: TF-IDF")
print("=" * 60)

tfidf_vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf_vectorizer.fit_transform(preprocessed_reviews)

print(f"Vocabulary Size: {len(tfidf_vectorizer.vocabulary_)}")
print(f"\nSample Vocabulary (first 20 words):")
sample_vocab_tfidf = list(tfidf_vectorizer.vocabulary_.keys())[:20]
print(sample_vocab_tfidf)
print(f"\nFeature Matrix Dimensions: {tfidf_matrix.shape}")
print(f"  (rows = reviews, columns = features/words)")

# ============================================
# COMPARISON DISCUSSION
# ============================================
print("\n" + "=" * 60)
print("COMPARISON: BoW vs TF-IDF")
print("=" * 60)
print("""
Bag of Words (BoW):
- Har word ka sirf COUNT store hota hai
- Sab words equally important hain
- Simple aur fast hai
- Example: agar "the" 10 baar aaya toh uska weight 10 hoga
  (lekin "the" important nahi hai sentiment ke liye!)

TF-IDF:
- Word count +Inverse Document Frequency dono use hoti hai
- Rare words ko zyada weight milta hai
- Common words ka weight kam ho jata hai
- Example: "fantastic" agar sirf 5 reviews mein aaya toh uska
  weight zyada hoga (zyada informative hai sentiment ke liye!)

Conclusion: TF-IDF better hai sentiment analysis ke liye
kyunke sentiment words usually rare hote hain aur TF-IDF
unhe zyada importance deta hai.
""")

print("Feature Extraction Complete!")