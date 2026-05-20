import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

data=pd.read_csv("data/IMDB Dataset.csv")

# print(data.head())
# print(data.shape)
# print(data["sentiment"].value_counts())

X=data["review"]
Y=data["sentiment"]

X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.2)

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train, Y_train)

predictions = model.predict(X_test)
# print(accuracy_score(Y_test, predictions))

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")