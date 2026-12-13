import pickle

import pandas as pd
import sklearn.compose._column_transformer as column_transformer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# final_model.pkl was saved with scikit-learn 1.6.1; restore the class it needs.
column_transformer._RemainderColsList = getattr(
    column_transformer, "_RemainderColsList", type("_RemainderColsList", (list,), {})
)

with open("../final_model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
def predict(data: dict):
    ocean = data.pop("ocean_proximity")
    for category in ("INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"):
        data[f"ocean_proximity_{category}"] = int(ocean == category)
    X = pd.DataFrame([data]).reindex(columns=model.feature_names_in_, fill_value=0)
    return {"predicted_price": float(model.predict(X)[0])}


@app.get("/housing.csv")
def housing_csv():
    return FileResponse("housing.csv")
