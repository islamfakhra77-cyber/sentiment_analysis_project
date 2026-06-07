import nltk
nltk.download('movie_reviews')
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import movie_reviews
import matplotlib.pyplot as plt

# ===== 1. Total Reviews =====
total_reviews = len(movie_reviews.fileids())
print(f"Total Number of Reviews: {total_reviews}")

# ===== 2. Positive aur Negative Count =====
pos_reviews = movie_reviews.fileids('pos')
neg_reviews = movie_reviews.fileids('neg')
print(f"Number of Positive Reviews: {len(pos_reviews)}")
print(f"Number of Negative Reviews: {len(neg_reviews)}")

# ===== 3. Class Distribution Chart =====
categories = ['Positive', 'Negative']
counts = [len(pos_reviews), len(neg_reviews)]

plt.figure(figsize=(6, 4))
plt.bar(categories, counts, color=['green', 'red'])
plt.title('Class Distribution of Movie Reviews')
plt.xlabel('Sentiment')
plt.ylabel('Number of Reviews')
plt.savefig('../results/class_distribution.png', bbox_inches='tight')
plt.show()
print("Chart saved to results/class_distribution.png")

# ===== 4. 5 Sample Positive Reviews =====
print("=" * 60)
print("5 SAMPLE POSITIVE REVIEWS")
print("=" * 60)
for i in range(5):
    review_text = movie_reviews.raw(fileids=pos_reviews[i])
    print(f"\n--- Positive Review {i+1} ---")
    print(review_text[:300])
    print("...")

# ===== 5. 5 Sample Negative Reviews =====
print("=" * 60)
print("5 SAMPLE NEGATIVE REVIEWS")
print("=" * 60)
for i in range(5):
    review_text = movie_reviews.raw(fileids=neg_reviews[i])
    print(f"\n--- Negative Review {i+1} ---")
    print(review_text[:300])
    print("...")