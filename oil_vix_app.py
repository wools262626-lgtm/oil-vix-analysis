"""
Flask application for analyzing the impact of crude oil price changes on market volatility (VIX).

- Retrieves data using Yahoo Finance (yfinance)
- Computes returns and regression model (Oil → VIX)
- Generates visualization and displays results via web interface
"""


from flask import Flask, render_template
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import os
import time

app = Flask(__name__)

# Global cache
cached_result = None
cache_timestamp = 0
CACHE_DURATION = 300  # seconds (5 minutes)

def compute_analysis():
    """
    Cached analysis with file fallback to avoid API rate limits.
    """
    global cached_result, cache_timestamp

    CACHE_DURATION = 300  # 5 minutes
    CACHE_FILE = "cache.pkl"

    current_time = time.time()

    # Memory cache
    if cached_result and (current_time - cache_timestamp < CACHE_DURATION):
        print("Using in-memory cache")
        return cached_result

    # File cache
    if os.path.exists(CACHE_FILE):
        file_time = os.path.getmtime(CACHE_FILE)
        if current_time - file_time < CACHE_DURATION:
            print("Using file cache")
            cached_result = pd.read_pickle(CACHE_FILE)
            return cached_result

    print("Fetching new data from API...")

    # API call (only if needed)
    oil_df = yf.download("CL=F", start="2026-02-01")
    vix_df = yf.download("^VIX", start="2026-02-01")

    # Flatten columns
    oil_df.columns = oil_df.columns.get_level_values(0)
    vix_df.columns = vix_df.columns.get_level_values(0)

    df = pd.concat([
        oil_df['Close'],
        vix_df['Close']
    ], axis=1)

    df.columns = ['Oil', 'VIX']
    df = df.dropna().sort_index()

    returns = df.pct_change().dropna()

    # Regression
    X = returns[['Oil']]
    y = returns['VIX']

    model = LinearRegression()
    model.fit(X, y)

    # Plot
    plt.figure(figsize=(6,4))
    plt.scatter(returns['Oil'], returns['VIX'], alpha=0.4)

    x_vals = np.linspace(returns['Oil'].min(), returns['Oil'].max(), 100)
    y_vals = model.coef_[0] * x_vals + model.intercept_

    plt.plot(x_vals, y_vals, color='red')
    plt.xlabel("Oil Changes")
    plt.ylabel("VIX Changes")
    plt.title("Oil Impact on VIX")

    if not os.path.exists("static"):
        os.makedirs("static")

    plt.savefig("static/plot.png")
    plt.close()

    result = {
        "correlation": round(returns['Oil'].corr(returns['VIX']), 4),
        "coefficient": round(model.coef_[0], 4),
        "intercept": round(model.intercept_, 4),
        "r2": round(model.score(X, y), 4),
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Save cache
    pd.to_pickle(result, CACHE_FILE)

    cached_result = result
    cache_timestamp = current_time

    return result

@app.route("/")
def home():
    result = compute_analysis()
    return render_template("index.html", data=result)

if __name__ == "__main__":
    app.run(debug=False)