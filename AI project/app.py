from flask import Flask, request, jsonify
import yfinance as yf
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from datetime import datetime, timedelta

app = Flask(__name__)

def fetch_data(symbol):
    """Fetches historical stock data from Yahoo Finance."""
    yf_symbol = symbol + ".NS"
    # Fetch a larger dataset for better ARIMA modeling
    df = yf.download(yf_symbol, period="2y", interval="1d")
    if df.empty:
        return None
    return df['Close']

@app.route('/predict')
def predict():
    """Predicts future stock prices using the ARIMA model and returns them in JSON format."""
    symbol = request.args.get('symbol', '').upper()
    
    # Check for a valid symbol
    if not symbol:
        return jsonify({"error": "Please enter a valid NSE stock symbol."}), 400

    # Fetch data
    try:
        data = fetch_data(symbol)
        if data is None or len(data) < 200:
            return jsonify({"error": "Invalid or insufficient data for this symbol. Try a different one."}), 404
    except Exception:
        return jsonify({"error": "Failed to fetch data for the given symbol."}), 500

    # Fit ARIMA model
    try:
        # Using a simple ARIMA(5,1,0) model as a starting point.
        # This can be optimized but works for a basic example.
        model = ARIMA(data, order=(5, 1, 0))
        model_fit = model.fit()

        # Forecast the next 10 trading days
        forecast = model_fit.forecast(steps=10)
        
        # Prepare the dates for the forecast
        last_date = data.index[-1]
        forecast_dates = [last_date + timedelta(days=i) for i in range(1, 11)]
        
        # Format the dates to be simple strings (e.g., 'YYYY-MM-DD')
        formatted_dates = [d.strftime('%Y-%m-%d') for d in forecast_dates]
        
        # Round the forecasted prices to two decimal places
        formatted_prices = [round(price, 2) for price in forecast.tolist()]

        # Return the data in the required JSON format for the frontend
        return jsonify({
            "symbol": symbol,
            "dates": formatted_dates,
            "prices": formatted_prices
        })
    except Exception as e:
        # Catch any errors during model fitting or forecasting
        return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500

if __name__ == '__main__':
    # Bind to all interfaces and use a safe default port (5000)
    # If 5000 is busy, you can manually change it to something else (e.g., 5050, 8000, etc.)
    app.run(host='0.0.0.0', port=5042, debug=True)
