# Create data_loader.py
import yfinance as yf
import pandas as pd
import numpy as np

class FinancialDataLoader:
    def __init__(self):
        self.data = {}
    
    def load_data(self, tickers, start_date, end_date):
        """Load financial data from Yahoo Finance"""
        for ticker in tickers:
            data = yf.download(ticker, start=start_date, end=end_date)
            self.data[ticker] = data
        return self.data
    
    def calculate_returns(self, price_series):
        """Calculate log returns"""
        return np.log(price_series / price_series.shift(1)).dropna()