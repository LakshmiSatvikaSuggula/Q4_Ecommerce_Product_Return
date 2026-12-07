import numpy as np, pandas as pd

NOMINAL = ["product_category","payment_method","price_band","rating_band"]

def engineer(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    df = df.copy()
    
    # Invalid -> NaN
    df.loc[df["actual_delivery_days"] < 0, "actual_delivery_days"] = np.nan
    df.loc[(df["historical_customer_rating"] < 0) |
           (df["historical_customer_rating"] > 5), "historical_customer_rating"] = np.nan

    # Discount cap
    bad = df["discount_amount_inr"] > df["original_price_inr"]
    df.loc[bad, "discount_amount_inr"] = df.loc[bad, "original_price_inr"] * 0.5

    # Impute
    for c, m in medians.items():
        df[c] = df[c].fillna(m)
    df["product_category"] = df["product_category"].fillna("Unknown")
    df["paid_price_inr"] = df["original_price_inr"] - df["discount_amount_inr"]

    # Features
    df["discount_pct"] = np.where(df["original_price_inr"] > 0,
                                  df["discount_amount_inr"]/df["original_price_inr"]*100, 0)
    df["delivery_delay"] = df["actual_delivery_days"] - df["promised_delivery_days"]
    df["is_late"] = (df["delivery_delay"] > 0).astype(int)
    df["return_frequency"] = np.where(df["previous_orders"] > 0,
                                      df["previous_returns"]/df["previous_orders"], 0)
    df["price_band"]  = pd.cut(df["paid_price_inr"], [0,1000,5000,10000,np.inf],
                               labels=["Low","Medium","High","Premium"])
    df["rating_band"] = pd.cut(df["historical_customer_rating"], [0,2,3.5,5],
                               labels=["Poor","Average","Good"])
    df["orders_per_return"] = df["previous_orders"] / (df["previous_returns"] + 1)
    return df

def to_matrix(df: pd.DataFrame, feature_cols: list, scaler):
    enc = pd.get_dummies(df, columns=NOMINAL, drop_first=True)
    enc = enc.reindex(columns=feature_cols, fill_value=0)
    return scaler.transform(enc[feature_cols])