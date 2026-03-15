from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np

app = FastAPI()

# Enable CORS so Flutter web/mobile can access API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model and encoder
model = joblib.load("food_model.pkl")
food_encoder = joblib.load("food_encoder.pkl")


@app.get("/")
def home():
    return {"message": "Food Recommendation API Running"}


@app.post("/predict")
def predict_food(data: dict):

    calories = data["calories"]
    carbs = data["carbohydrates"]
    protein = data["protein"]
    fats = data["fats"]
    sugar = data["free_sugar"]
    fibre = data["fibre"]
    sodium = data["sodium"]
    calcium = data["calcium"]
    iron = data["iron"]
    vitamin_c = data["vitamin_c"]
    folate = data["folate"]

    features = np.array([[calories, carbs, protein, fats,
                          sugar, fibre, sodium, calcium,
                          iron, vitamin_c, folate]])

    prediction = model.predict(features)

    food = food_encoder.inverse_transform(prediction)[0]

    return {"recommended_food": food}