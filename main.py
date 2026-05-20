from fastapi import FastAPI
import joblib
from pydantic import BaseModel

app=FastAPI()
model=joblib.load("model.pkl")
vectorizer=joblib.load("vectorizer.pkl")

class Review(BaseModel):
    text:str

@app.post("/predict")
def predict(review:Review):
    transformed=vectorizer.transform([review.text])
    prediction=model.predict(transformed)
    return {"sentiment":prediction[0]}