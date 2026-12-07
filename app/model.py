import joblib, pandas as pd
from pathlib import Path
from app.features import engineer, to_matrix

ART = Path(__file__).resolve().parent.parent / "artifacts"

class ReturnModel:
    def __init__(self):
        self.model        = joblib.load(ART / "model.joblib")
        self.scaler       = joblib.load(ART / "scaler.joblib")
        self.feature_cols = joblib.load(ART / "feature_cols.joblib")
        self.medians      = joblib.load(ART / "medians.joblib")
        self.threshold    = 0.5
        
        # Fix for scikit-learn version mismatch
        if not hasattr(self.model, "multi_class"):
            self.model.multi_class = "auto"
    
    def predict(self, orders: list[dict]) -> list[dict]:
        df = pd.DataFrame(orders)
        df = engineer(df, self.medians)
        X = to_matrix(df, self.feature_cols, self.scaler)
        probs = self.model.predict_proba(X)[:, 1]

        out = []
        for i, p in enumerate(probs):
            tier = "Low" if p < 0.35 else "Medium" if p < 0.55 else "High"
            out.append({
                "order_id": orders[i]["order_id"],
                "return_probability": round(float(p), 4),
                "predicted_return": bool(p >= self.threshold),
                "risk_tier": tier,
            })
        return out

_model = None
def get_model() -> ReturnModel:
    global _model
    if _model is None:
        _model = ReturnModel()
    return _model