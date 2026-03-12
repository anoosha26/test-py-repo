import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

print("Step 1: Loading dataset...")

# Added on_bad_lines='skip' to automatically ignore any messy text rows that cause errors
#  Added encoding='utf-8' to make sure special characters in the text are read correctly
data = pd.read_csv("../Datasets/fake_news.csv", on_bad_lines='skip', encoding='utf-8')

print("Step 2: Dataset loaded")
print("Total rows:", len(data))

# It will print the REAL column names that Pandas sees in your file.
print("Columns in your dataset are:", data.columns.tolist())

print("Step 3: Selecting columns")

# When you run the code, look at the terminal. 
# If it says your columns are ['text', 'label'], you MUST change 'type' to 'label' below!
data = data[['text', 'type']]
data = data.dropna()

print("Rows after cleaning:", len(data))

X = data['text']
y = data['type']

print("Step 4: Converting text to vectors")

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_vectorized = vectorizer.fit_transform(X)

print("Step 5: Training model")

model = LogisticRegression()
model.fit(X_vectorized, y)

print("Step 6: Saving model")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model saved successfully")