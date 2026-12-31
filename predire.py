# Pour l'interface. Ce fichier doit être à côté du dossier "modeles/".
# pip install pandas numpy scikit-learn xgboost tensorflow joblib
import numpy as np, pandas as pd, joblib

meta = joblib.load("modeles/meta.joblib")
scaler = joblib.load("modeles/scaler.joblib")
FICHIERS = {"Random Forest": "random_forest", "XGBoost": "xgboost",
            "Regression logistique": "regression_logistique", "LSTM": "lstm"}

def predire(df, nom="Random Forest"):
    """df : tableau avec les mêmes colonnes que le dataset. Renvoie classe + confiance."""
    manquantes = [c for c in meta["features"] if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {manquantes}")
    X = df[meta["features"]].replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        raise ValueError("Le fichier contient des valeurs vides ou infinies.")
    X = scaler.transform(X.astype("float32")).astype("float32")
    if nom == "LSTM":
        from tensorflow.keras.models import load_model
        proba = load_model("modeles/lstm.keras").predict(X.reshape(len(X), 1, X.shape[1]), verbose=0)
    else:
        proba = joblib.load(f"modeles/{FICHIERS[nom]}.joblib").predict_proba(X)
    return pd.DataFrame({"prediction": np.array(meta["classes"])[proba.argmax(1)],
                         "confiance": proba.max(1)}, index=df.index)

if __name__ == "__main__":
    ex = pd.read_csv("modeles/exemple_test.csv")
    res = predire(ex)
    print(res.head(10))
    print("Bonnes réponses sur l'exemple :", (res["prediction"] == ex["label_reel"]).mean())
