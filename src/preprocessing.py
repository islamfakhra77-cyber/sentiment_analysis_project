import re
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def preprocess_text(text):
    """Complete NLP preprocessing pipeline"""
    
    # Step 1: Lowercasing
    text = text.lower()
    
    # Step 2: Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    
    # Step 3: Remove special characters & numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Step 4: Tokenization
    tokens = word_tokenize(text)
    
    # Step 5: Stop-word removal
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Step 6: Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return tokens


# ===== DEMO: One example review after each step =====
from nltk.corpus import movie_reviews

# Ek positive review lo
sample = movie_reviews.raw(fileids=movie_reviews.fileids('pos')[0])

print("ORIGINAL REVIEW:")
print(sample[:300])
print("\n" + "=" * 60)

# Step 1: Lowercasing
step1 = sample.lower()
print("\nAFTER STEP 1 - Lowercasing:")
print(step1[:300])

# Step 2: Remove punctuation
step2 = re.sub(r'[^\w\s]', '', step1)
print("\nAFTER STEP 2 - Punctuation Removal:")
print(step2[:300])

# Step 3: Remove special characters & numbers
step3 = re.sub(r'[^a-zA-Z\s]', '', step2)
print("\nAFTER STEP 3 - Special Characters & Numbers Removal:")
print(step3[:300])

# Step 4: Tokenization
step4 = word_tokenize(step3)
print("\nAFTER STEP 4 - Tokenization:")
print(step4[:20])

# Step 5: Stop-word removal
stop_words = set(stopwords.words('english'))
step5 = [word for word in step4 if word not in stop_words]
print("\nAFTER STEP 5 - Stop-word Removal:")
print(step5[:20])

# Step 6: Lemmatization
lemmatizer = WordNetLemmatizer()
step6 = [lemmatizer.lemmatize(word) for word in step5]
print("\nAFTER STEP 6 - Lemmatization:")
print(step6[:20])

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE!")