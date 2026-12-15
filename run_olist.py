"""Paper 3 - Delivery performance and customer satisfaction in e-commerce (Olist Brazilian E-Commerce).

Usage: python run_olist.py --data ../data/olist --out ../results
`--data` is the folder holding the Olist CSV files (olist_orders_dataset.csv etc.).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance
sys.path.insert(0, os.path.dirname(__file__))
from common_stats import ols, logit, drop_degenerate

F = lambda d, n: os.path.join(d, f"olist_{n}_dataset.csv")


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def build(d):
    ts = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
          "order_delivered_customer_date", "order_estimated_delivery_date"]
    o = pd.read_csv(F(d, "orders"), parse_dates=ts)
    it = pd.read_csv(F(d, "order_items"))
    rv = pd.read_csv(F(d, "order_reviews"), parse_dates=["review_creation_date"])
    cu = pd.read_csv(F(d, "customers"))
    se = pd.read_csv(F(d, "sellers"))
    pr = pd.read_csv(F(d, "products"))
    pay = pd.read_csv(F(d, "order_payments"))
    tr = os.path.join(d, "product_category_name_translation.csv")
    if os.path.exists(tr):                      # English category names for reporting
        t = pd.read_csv(tr); m = dict(zip(t.iloc[:, 0], t.iloc[:, 1]))
        pr["product_category_name"] = pr["product_category_name"].map(lambda x: m.get(x, x))
    geo = pd.read_csv(F(d, "geolocation")).groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()

    o = o[(o.order_status == "delivered") & o.order_delivered_customer_date.notna()].copy()
    # one review per order: keep the latest
    rv = rv.sort_values("review_creation_date").drop_duplicates("order_id", keep="last")[["order_id", "review_score"]]
    it = it.merge(se, on="seller_id", how="left").merge(pr[["product_id", "product_category_name", "product_weight_g"]],
                                                         on="product_id", how="left")
    agg = it.groupby("order_id").agg(n_items=("order_item_id", "count"), n_sellers=("seller_id", "nunique"),
                                      price=("price", "sum"), freight=("freight_value", "sum"),
                                      weight_kg=("product_weight_g", lambda x: x.sum() / 1000),
                                      seller_zip=("seller_zip_code_prefix", "first"),
                                      seller_state=("seller_state", "first"),
                                      category=("product_category_name", "first")).reset_index()
    pa = pay.groupby("order_id").agg(installments=("payment_installments", "max"),
                                     pay_type=("payment_type", "first")).reset_index()
    df = o.merge(rv, on="order_id").merge(agg, on="order_id").merge(pa, on="order_id", how="left") \
          .merge(cu[["customer_id", "customer_zip_code_prefix", "customer_state"]], on="customer_id")
    c = geo.reindex(df.customer_zip_code_prefix).values; s = geo.reindex(df.seller_zip).values
    df["distance_km"] = haversine(c[:, 0], c[:, 1], s[:, 0], s[:, 1])
    day = np.timedelta64(1, "D")
    df["promised_days"] = (df.order_estimated_delivery_date - df.order_purchase_timestamp) / day
    df["actual_days"] = (df.order_delivered_customer_date - df.order_purchase_timestamp) / day
    df["delay_days"] = (df.order_delivered_customer_date - df.order_estimated_delivery_date) / day
    df["approval_hours"] = (df.order_approved_at - df.order_purchase_timestamp) / np.timedelta64(1, "h")
    df["handling_days"] = (df.order_delivered_carrier_date - df.order_purchase_timestamp) / day
    df["late"] = (df.delay_days > 0).astype(float)
    df["bad_review"] = (df.review_score <= 2).astype(int)
    df["freight_ratio"] = df.freight / df.price.clip(lower=1)
    df["same_state"] = (df.customer_state == df.seller_state).astype(float)
    df["multi_seller"] = (df.n_sellers > 1).astype(float)
    df["month"] = df.order_purchase_timestamp.dt.to_period("M")
    df = df[(df.actual_days >= 0) & (df.promised_days > 0)]
    # keep the period with steady volumes (Jan 2017 - Aug 2018); 2016 months hold only a few hundred orders
    df = df[(df.order_purchase_timestamp >= "2017-01-01") & (df.order_purchase_timestamp < "2018-09-01")]
    return df


def delay_bins(x):
    return pd.cut(x, [-np.inf, -10, -3, 0, 3, 7, 14, np.inf],
                  labels=["≥10 days early", "3–9 early", "0–2 early", "1–3 late", "4–7 late", "8–14 late", ">14 late"])


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = build(a.data)
    print("delivered orders with reviews:", len(df))
    desc = df[["review_score", "bad_review", "late", "delay_days", "actual_days", "promised_days", "freight",
               "price", "freight_ratio", "distance_km", "n_items", "multi_seller", "same_state"]].describe().T
    desc.to_csv(f"{a.out}/table1_descriptives.csv")

    # Table 2 / Fig 1: review score by delivery delay band
    df["delay_band"] = delay_bins(df.delay_days)
    t2 = df.groupby("delay_band", observed=True).agg(n=("order_id", "count"), mean_score=("review_score", "mean"),
                                                      bad_share=("bad_review", "mean"))
    t2.to_csv(f"{a.out}/table2_score_by_delay.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(t2.index.astype(str), t2.mean_score, color=["#4f81bd"] * 3 + ["#c0504d"] * 4)
    ax.set_ylim(1, 5); ax.set_ylabel("Mean review score (1–5)"); ax.set_xlabel("Delivery relative to promised date")
    plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(f"{a.out}/fig1_score_by_delay.png", dpi=300)
    plt.close(fig)

    # Table 3: explanatory regressions (OLS on score, logit on bad review), SEs clustered by customer state
    m = df.dropna(subset=["distance_km", "approval_hours"]).copy()
    top_cats = m.category.value_counts().index[:15]
    X = pd.DataFrame({"const": 1.0, "late": m.late, "delay_if_late": m.delay_days.clip(lower=0),
                      "early_days": (-m.delay_days).clip(lower=0), "promised_days": m.promised_days,
                      "log_freight": np.log1p(m.freight), "freight_ratio": m.freight_ratio,
                      "log_price": np.log1p(m.price), "log_distance": np.log1p(m.distance_km),
                      "n_items": m.n_items, "multi_seller": m.multi_seller, "same_state": m.same_state,
                      "installments": m.installments.fillna(1)})
    X = pd.concat([X, pd.get_dummies(m.category.where(m.category.isin(top_cats), "other"), prefix="cat",
                                     drop_first=True, dtype=float),
                   pd.get_dummies(m.month.astype(str), prefix="m", drop_first=True, dtype=float)], axis=1)
    X = X.iloc[:, drop_degenerate(X.values, list(X.columns))]
    core = [c for c in X.columns if not c.startswith(("cat_", "m_"))]
    r_ols = ols(X.values, m.review_score.values, clusters=m.customer_state.values, names=X.columns)
    r_log = logit(X.values, m.bad_review.values, clusters=m.customer_state.values, names=X.columns)
    t3 = pd.concat({"OLS_score": r_ols.loc[core, ["coef", "se", "p"]],
                    "Logit_bad": r_log.loc[core, ["coef", "se", "p", "odds_ratio"]]}, axis=1)
    t3.to_csv(f"{a.out}/table3_regressions.csv"); print(t3.round(3))
    pd.DataFrame({"n": [len(m)], "r2_ols": [r_ols.attrs["r2"]]}).to_csv(f"{a.out}/table3_fit.csv", index=False)

    # Prediction: will this order get a bad review?  Time-based split (train on earlier months).
    pre = ["promised_days", "freight", "freight_ratio", "price", "distance_km", "n_items", "n_sellers",
           "same_state", "installments", "approval_hours", "weight_kg"]          # known at dispatch
    post = pre + ["actual_days", "delay_days", "handling_days"]                   # known after delivery
    m = m.sort_values("order_purchase_timestamp")
    cut = m.order_purchase_timestamp.quantile(0.8)
    tr, te = m[m.order_purchase_timestamp <= cut], m[m.order_purchase_timestamp > cut]
    rows, imps = [], {}
    for name, feats in [("Pre-delivery features", pre), ("With delivery outcome", post)]:
        for mname, model in [("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                             ("Gradient boosting", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                                  random_state=42))]:
            Xtr, Xte = tr[feats].fillna(tr[feats].median()), te[feats].fillna(tr[feats].median())
            model.fit(Xtr, tr.bad_review)
            p = model.predict_proba(Xte)[:, 1]
            k = int(0.1 * len(p)); top = te.bad_review.values[np.argsort(-p)[:k]].mean()
            rows.append({"feature_set": name, "model": mname, "roc_auc": roc_auc_score(te.bad_review, p),
                         "pr_auc": average_precision_score(te.bad_review, p), "base_rate": te.bad_review.mean(),
                         "precision_top10": top})
            if mname == "Gradient boosting":
                r = permutation_importance(model, Xte, te.bad_review, scoring="roc_auc", n_repeats=10, random_state=42)
                imps[name] = pd.Series(r.importances_mean, index=feats)
    pd.DataFrame(rows).to_csv(f"{a.out}/table4_prediction.csv", index=False)
    pd.DataFrame(imps).to_csv(f"{a.out}/table5_importance.csv")
    print(pd.DataFrame(rows).round(3))
    imp = imps["Pre-delivery features"].sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.5)); ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set_xlabel("Fall in test ROC-AUC when shuffled"); fig.tight_layout()
    fig.savefig(f"{a.out}/fig2_importance_pre.png", dpi=300); plt.close(fig)

    # Late-delivery share and mean score by customer state (operational map table)
    st = df.groupby("customer_state").agg(n=("order_id", "count"), late_share=("late", "mean"),
                                          mean_score=("review_score", "mean"), mean_days=("actual_days", "mean"))
    st.sort_values("late_share", ascending=False).to_csv(f"{a.out}/table6_by_state.csv")
    json.dump(vars(a), open(f"{a.out}/run_config.json", "w"), indent=2)
    print("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/olist")
    ap.add_argument("--out", default="../results")
    main(ap.parse_args())
