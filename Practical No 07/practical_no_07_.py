# Practical 7: Text Analytics Preprocessing

import nltk
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer


required_packages = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "wordnet",
]

for package in required_packages:
    nltk.download(package, quiet=True)

text = "Text analytics is the process of analyzing text data to extract useful information."

tokens = word_tokenize(text)
print("Original text:")
print(text)

print("\nTokens:")
print(tokens)

pos_tags = pos_tag(tokens)
print("\nPOS Tags:")
print(pos_tags)

stop_words = set(stopwords.words("english"))
filtered_tokens = [word for word in tokens if word.isalpha() and word.lower() not in stop_words]
print("\nAfter stop word removal:")
print(filtered_tokens)

stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in filtered_tokens]
print("\nStemmed words:")
print(stemmed_words)

lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word.lower()) for word in filtered_tokens]
print("\nLemmatized words:")
print(lemmatized_words)

documents = [
    text,
    "Data analytics and text mining help extract patterns from large documents.",
]

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(documents)

print("\nTF-IDF Features:")
print(vectorizer.get_feature_names_out())
print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())
