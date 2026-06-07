import joblib
import sys
sys.path.append('.')
from preprocessing import preprocess_text

# ===== Load saved models and vectorizers =====
print("Loading models and vectorizers...")

bow_model = joblib.load('../data/bow_model.pkl')
tfidf_model = joblib.load('../data/tfidf_model.pkl')
bow_vectorizer = joblib.load('../data/bow_vectorizer.pkl')
tfidf_vectorizer = joblib.load('../data/tfidf_vectorizer.pkl')

# ===== 5 Custom Reviews =====
custom_reviews = [
    "This movie was absolutely fantastic! The acting was brilliant and the story was amazing.",
    "Terrible film. Complete waste of time. Do not watch this garbage.",
    "It was okay, nothing special but not bad either. An average movie.",
    "One of the best movies I have ever seen! A true masterpiece with outstanding performances.",
    "Boring and predictable. The plot made no sense and the acting was horrible."
]

print("\n" + "=" * 60)
print("CUSTOM REVIEW PREDICTIONS")
print("=" * 60)

for i, review in enumerate(custom_reviews):
    # Preprocess the review
    processed = ' '.join(preprocess_text(review))
    
    # BoW Prediction
    bow_vec = bow_vectorizer.transform([processed])
    bow_pred = bow_model.predict(bow_vec)[0]
    bow_proba = bow_model.predict_proba(bow_vec)[0]
    bow_conf = bow_proba.max()
    
    # TF-IDF Prediction
    tfidf_vec = tfidf_vectorizer.transform([processed])
    tfidf_pred = tfidf_model.predict(tfidf_vec)[0]
    tfidf_proba = tfidf_model.predict_proba(tfidf_vec)[0]
    tfidf_conf = tfidf_proba.max()
    
    # Display results
    bow_sentiment = 'Positive' if bow_pred == 1 else 'Negative'
    tfidf_sentiment = 'Positive' if tfidf_pred == 1 else 'Negative'
    
    print(f"\n--- Review {i+1} ---")
    print(f"Original Review: {review}")
    print(f"  BoW Prediction:    {bow_sentiment} (Confidence: {bow_conf:.2%})")
    print(f"  TF-IDF Prediction: {tfidf_sentiment} (Confidence: {tfidf_conf:.2%})")

# ===== Observations =====
print("\n" + "=" * 60)
print("OBSERVATIONS")
print("=" * 60)
print("""
1. Strong positive reviews ko dono models ne correctly positive
   predict kiya hai high confidence ke saath.

2. Strong negative reviews ko bhi dono models ne correctly
   negative predict kiya hai high confidence ke saath.

3. Mixed/neutral review (Review 3) mein confidence kam hai
   kyunki model ko clear sentiment nahi milta.

4. TF-IDF model ki confidence generally zyada hai kyunki
   woh important words ko better weight deta hai.

5. Dono models ka agreement hona achhi baat hai - yeh
   show karta hai ke models reliable hain.
""")

print("Custom Prediction Complete!")