from fastapi import FastAPI
import joblib
import numpy as np

# Load the trained model
model = joblib.load("iris_model.pkl")

# Create FastAPI app
app = FastAPI()

@app.get("/")
def root():
    return {"message": "Iris Model API is running"}

@app.post("/predict")
def predict(features: list[float]):
    """
    features should be: [sepal_length, sepal_width, petal_length, petal_width]
    """
    prediction = model.predict([np.array(features)])
    return {"prediction": int(prediction[0])}
