# Movie Sentiment API

A machine learning API that reads a movie review and tells you 
whether it is positive or negative.

## How to train the model
Run this command to train the model on 50,000 IMDB movie reviews:
python train.py

This will create two files — model.pkl and vectorizer.pkl

## How to run the API
uvicorn main:app --reload

Then open http://127.0.0.1:8000/docs to test it live.

## Tech Stack
- Python
- scikit-learn — ML model training
- FastAPI — REST API
- joblib — saving and loading the model
- pandas — data loading

## API Usage
Send a POST request to /predict:
{"text": "This movie was absolutely brilliant"}

Response:
{"sentiment": "positive"}

## Model Accuracy
89.9% accuracy on 10,000 unseen reviews