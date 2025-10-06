# Email Spam Detection using Machine Learning
# Case Study Example

# Step 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load Dataset
# Dataset: "spam.csv" (You can download from Kaggle or UCI ML Repo)
df = pd.read_csv("spam.csv", encoding="latin-1")

# Dataset usually has extra columns, clean it
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Step 3: Convert labels (ham = 0, spam = 1)
df['label_num'] = df.label.map({'ham':0, 'spam':1})

# Step 4: Split data
X = df['message']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 5: Feature Extraction (Bag of Words + TF-IDF)
count_vect = CountVectorizer()
X_train_counts = count_vect.fit_transform(X_train)

tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)

# Step 6: Train Model (Naive Bayes)
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Step 7: Predict on Test Data
X_test_counts = count_vect.transform(X_test)
X_test_tfidf = tfidf_transformer.transform(X_test_counts)

y_pred = model.predict(X_test_tfidf)

# Step 8: Evaluate Model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 9: Try a sample prediction
sample = ["Congratulations! You have won a free lottery ticket. Click here to claim now."]
sample_counts = count_vect.transform(sample)
sample_tfidf = tfidf_transformer.transform(sample_counts)
print("\nSample Prediction:", model.predict(sample_tfidf))  # 1 = spam, 0 = ham

