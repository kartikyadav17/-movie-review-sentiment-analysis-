import pandas as pd
import numpy as np
import re
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Download required NLTK data
nltk.download('stopwords')

# Initialize stopwords and patterns
stopwords_set = set(stopwords.words('english'))
emoji_pattern = re.compile('(?::|;|=)(?:-)?(?:\)|\(|D|P)')

def preprocessing(text):
    text = re.sub('<[^>]*>', '', text)
    emojis = emoji_pattern.findall(text)
    text = re.sub('[\W+]', ' ', text.lower()) + ' '.join(emojis).replace('-', '')
    prter = PorterStemmer()
    text = [prter.stem(word) for word in text.split() if word not in stopwords_set]
    return " ".join(text)

print("Loading data...")
data = pd.read_csv('Train.csv')
print(f"Dataset shape: {data.shape}")

print("Preprocessing text...")
data['text'] = data['text'].apply(lambda x: preprocessing(str(x)))

print("Creating TF-IDF features...")
tfidf = TfidfVectorizer(strip_accents=None, lowercase=False, preprocessor=None)
y = data.label.values
x = tfidf.fit_transform(data.text)

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(x, y, random_state=1, test_size=0.2)

print("Training model...")
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

print("Evaluating model...")
accuracy = clf.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.2f}")

print("Saving model and vectorizer...")
pickle.dump(clf, open('clf.pkl', 'wb'))
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))

print("Training completed! You can now run the Flask app.")