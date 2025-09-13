import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from flask import Flask, jsonify, request
from flask_cors import CORS
import json
import os

# -----------------------
# 1) Preprocessing: geo-binning and time windowing
# -----------------------
def add_geo_bin(df, decimals=3):
    df['lat_bin'] = df['latitude'].round(decimals)
    df['lng_bin'] = df['longitude'].round(decimals)
    df['cell_id'] = df['lat_bin'].astype(str) + "_" + df['lng_bin'].astype(str)
    # centroid for each cell
    cell_centroids = df.groupby('cell_id')[['lat_bin','lng_bin']].mean().reset_index()
    return df, cell_centroids

def aggregate_counts(df, window='D'):
    df['date'] = pd.to_datetime(df['date'])
    group = df.groupby(['cell_id','disease','date']).size().reset_index(name='count')

    all_cells = group['cell_id'].unique()
    all_diseases = group['disease'].unique()
    min_date = group['date'].min()
    max_date = group['date'].max()
    idx = pd.date_range(min_date, max_date, freq=window)

    rows = []
    for c in all_cells:
        for d in all_diseases:
            tmp = group[(group.cell_id==c)&(group.disease==d)].set_index('date').reindex(idx, fill_value=0).reset_index()
            tmp['cell_id']=c; tmp['disease']=d
            tmp.rename(columns={'index':'date'}, inplace=True)
            rows.append(tmp[['cell_id','disease','date','count']])
    return pd.concat(rows, ignore_index=True)

# -----------------------
# 2) Feature engineering
# -----------------------
def make_features(df_agg):
    df = df_agg.copy()
    df = df.sort_values(['cell_id','disease','date'])

    df['count_1d'] = df.groupby(['cell_id','disease'])['count'].shift(1).fillna(0)
    df['count_3d_mean'] = (
        df.groupby(['cell_id','disease'])['count']
        .rolling(3, min_periods=1).mean()
        .reset_index(level=[0,1], drop=True)
        .shift(1).fillna(0)
    )
    df['dow'] = df['date'].dt.dayofweek
    df['dayofyear'] = df['date'].dt.dayofyear

    df['target_next'] = df.groupby(['cell_id','disease'])['count'].shift(-1).fillna(0)
    df['growth_rate_target'] = (df['target_next'] / (df['count'] + 1)) - 1
    df = df.dropna(subset=['target_next'])
    return df

# -----------------------
# 3) Train models
# -----------------------
def train_model(df_features):
    features = ['count','count_1d','count_3d_mean','dow','dayofyear']
    X = df_features[features]
    y = df_features['target_next']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

    model = xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    rmse = mean_squared_error(y_test, preds) ** 0.5
    print("📊 Count prediction RMSE:", rmse)
    return model, features

def train_growth_model(df_features):
    features = ['count','count_1d','count_3d_mean','dow','dayofyear']
    X = df_features[features]
    y = df_features['growth_rate_target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

    rf = RandomForestRegressor(n_estimators=100, random_state=2)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)

    rmse = mean_squared_error(y_test, preds) ** 0.5
    print("📊 Growth rate RMSE:", rmse)
    return rf

# -----------------------
# 4) Predictions for frontend
# -----------------------
def predict_for_frontend(model_count, model_growth, df_features, features, cell_centroids):
    last = df_features.groupby(['cell_id','disease']).tail(1).reset_index(drop=True)
    X_last = last[features]

    pred_counts = model_count.predict(X_last)
    pred_growth = model_growth.predict(X_last)

    out = []
    for i,row in last.iterrows():
        cell = row['cell_id']
        centroid = cell_centroids[cell_centroids.cell_id==cell].iloc[0]
        out.append({
            'cell_id': cell,
            'disease': row['disease'],
            'lat': float(centroid['lat_bin']),
            'lng': float(centroid['lng_bin']),
            'predicted_count': float(max(0, pred_counts[i])),
            'growth_rate': float(pred_growth[i])
        })
    return out

# -----------------------
# 5) Flask server
# -----------------------
def build_and_run_server(csv_path="patients.csv"):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded dataset: {len(df)} records from {csv_path}")
        print("🦠 Diseases:", df['disease'].unique())
        print("📅 Date range:", df['date'].min(), "→", df['date'].max())
    else:
        raise FileNotFoundError(f"{csv_path} not found! Please run generate_patients_csv.py first.")

    df, cell_centroids = add_geo_bin(df, decimals=3)
    df_agg = aggregate_counts(df)
    df_features = make_features(df_agg)

    model_count, features = train_model(df_features)
    model_growth = train_growth_model(df_features)

    predictions = predict_for_frontend(model_count, model_growth, df_features, features, cell_centroids)

    with open('predictions.json','w') as f:
        json.dump(predictions, f, indent=2)

    app = Flask(__name__)
    CORS(app)

    @app.route('/predictions', methods=['GET'])
    def get_predictions():
        disease = request.args.get('disease', None)
        with open('predictions.json','r') as f:
            data = json.load(f)
        if disease:
            data = [d for d in data if d['disease']==disease]
        for d in data:
            d['heatmap_weight'] = d['predicted_count'] * (1 + max(0, d['growth_rate']))
        return jsonify(data)

    print("🚀 Serving at http://127.0.0.1:5000/predictions")
    app.run(debug=True, port=5000)

if __name__ == '__main__':
    build_and_run_server("patients.csv")
