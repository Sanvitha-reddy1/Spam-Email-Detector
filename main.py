import pandas as pd
import pickle
df = pd.read_csv("dataset/spam.csv", encoding="latin-1")
print("first 5 rows of the dataset:")
print(df.head())
print("Shape of the dataset:")
print(df.shape)
print("Columns in the dataset:")
print(df.columns)
print("Dataset information:")
print(df.info())
print("Number of null values in each column:")
print(df.isnull().sum())
print("Dropping unnecessary columns...")
df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])
print("Shape of the dataset after dropping columns:")
print(df.shape)
df.columns = ["label", "message"]
print("\nColumns after renaming:")
print(df.columns)
print("\nNumber of duplicate rows:")
print(df.duplicated().sum())
df = df.drop_duplicates()
print("Shape of the dataset after dropping duplicates:")    
print(df.shape)
print(df.isnull().sum())
print("Unique labels:")
print(df["label"].unique())
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})
print(df.head())

from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["message"])
y = df["label"]
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("Training Features:", X_train.shape)
print("Testing Features :", X_test.shape)

print("Training Labels  :", y_train.shape)
print("Testing Labels   :", y_test.shape)

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
model = MultinomialNB()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

cm = confusion_matrix(y_test, predictions)

print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

user_message = input("Enter your message: ")

message_vector = vectorizer.transform([user_message])

prediction = model.predict(message_vector)

if prediction[0] == 1:
    print("Prediction: 🚫 SPAM")
else:
    print("Prediction: ✅ HAM")

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)
with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)
print("Model and vectorizer saved successfully!")