# Oil Price Impact on Market Volatility (VIX)

## Overview
This project analyzes the relationship between crude oil price changes and market volatility (VIX), with a focus on recent geopolitical events.
The analysis is performed using Python and includes data retrieval, statistical modeling, and visualization.

## Features
- Data retrieval using Yahoo Finance API (yfinance)
- Time series alignment and return calculation
- Correlation analysis
- Linear regression modeling (Oil → VIX)
- Interactive visualization via Flask web application

## Project Structure
-'oil__vix_analysis.ipynb': Exploratory data analysis and modeling
-'oil\_vix\_app.py': Full stack web application (Flask backend + HTML frontend)
-'templates': Frontend UI
-'static': Generated plots

## How to Run
Install dependencies:
pip install -r requirements.txt

Run the application:
python oil_vix_app.py

Open in browser:
http://127.0.0.1:5000/

## Sample Output
static\plot.png