# test_real_stock_hmm.py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from hmm_basic import BasicHMM

def download_stock_data(ticker, start_date, end_date):
    """Download stock data from Yahoo Finance"""
    print(f"Downloading data for {ticker}...")
    stock_data = yf.download(ticker, start=start_date, end=end_date)
    return stock_data

def prepare_features(data):
    """Calculate returns and technical indicators"""
    # Calculate log returns
    data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
    
    # Calculate rolling volatility (20-day)
    data['Volatility'] = data['Log_Returns'].rolling(window=20).std()
    
    # Calculate rolling mean return (20-day)
    data['Mean_Return'] = data['Log_Returns'].rolling(window=20).mean()
    
    # Calculate RSI (14-day)
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def test_hmm_on_stock_data(ticker='AAPL', years=5):
    """Test HMM on real stock data"""
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * years)
    
    # Download and prepare data
    stock_data = download_stock_data(ticker, start_date, end_date)
    stock_data = prepare_features(stock_data)
    
    print(f"Data shape: {stock_data.shape}")
    print(f"Date range: {stock_data.index[0]} to {stock_data.index[-1]}")
    
    # Use log returns as our primary data
    returns = stock_data['Log_Returns'].values
    volatility = stock_data['Volatility'].values
    rsi = stock_data['RSI'].values
    
    print(f"Returns stats - Mean: {returns.mean():.6f}, Std: {returns.std():.6f}")
    print(f"Volatility stats - Mean: {volatility.mean():.6f}, Std: {volatility.std():.6f}")
    
    # Test 1: HMM on returns only
    print("\n" + "="*50)
    print("TEST 1: HMM on Returns Only")
    print("="*50)
    
    hmm_returns = BasicHMM(n_states=2)
    gamma_returns, log_likelihood_returns = hmm_returns.baum_welch(
        returns, max_iter=100, tolerance=1e-6
    )
    
    predicted_states_returns = hmm_returns.predict_regimes(returns)
    
    # Analyze regime characteristics
    analyze_regimes(returns, predicted_states_returns, "Returns")
    
    # Test 2: HMM on volatility only
    print("\n" + "="*50)
    print("TEST 2: HMM on Volatility Only")
    print("="*50)
    
    hmm_volatility = BasicHMM(n_states=2)
    gamma_vol, log_likelihood_vol = hmm_volatility.baum_welch(
        volatility, max_iter=100, tolerance=1e-6
    )
    
    predicted_states_vol = hmm_volatility.predict_regimes(volatility)
    analyze_regimes(volatility, predicted_states_vol, "Volatility")
    
    # Test 3: HMM on normalized combined features
    print("\n" + "="*50)
    print("TEST 3: HMM on Combined Features")
    print("="*50)
    
    # Combine returns and volatility (normalized)
    combined_features = np.column_stack([
        (returns - returns.mean()) / returns.std(),
        (volatility - volatility.mean()) / volatility.std()
    ])
    
    # For simplicity, use the first principal component or just sum
    combined_signal = combined_features[:, 0] + combined_features[:, 1]
    
    hmm_combined = BasicHMM(n_states=2)
    gamma_combined, log_likelihood_combined = hmm_combined.baum_welch(
        combined_signal, max_iter=100, tolerance=1e-6
    )
    
    predicted_states_combined = hmm_combined.predict_regimes(combined_signal)
    analyze_regimes(combined_signal, predicted_states_combined, "Combined Features")
    
    # Plot results
    plot_stock_analysis(stock_data, returns, predicted_states_returns, 
                       predicted_states_vol, predicted_states_combined,
                       hmm_returns, hmm_volatility, hmm_combined)
    
    return (stock_data, hmm_returns, hmm_volatility, hmm_combined,
            predicted_states_returns, predicted_states_vol, predicted_states_combined)

def analyze_regimes(data, states, feature_name):
    """Analyze the characteristics of each regime"""
    unique_states = np.unique(states)
    
    print(f"\n{feature_name} - Regime Analysis:")
    print("-" * 30)
    
    for state in unique_states:
        state_data = data[states == state]
        state_fraction = len(state_data) / len(data)
        
        print(f"Regime {state}:")
        print(f"  Fraction of time: {state_fraction:.3f} ({len(state_data)} periods)")
        print(f"  Mean: {state_data.mean():.6f}")
        print(f"  Std: {state_data.std():.6f}")
        print(f"  Min: {state_data.min():.6f}")
        print(f"  Max: {state_data.max():.6f}")
        
        # Calculate persistence (average duration in this regime)
        state_changes = np.diff(states == state, prepend=False)
        regime_periods = []
        current_period = 0
        
        for i in range(len(state_changes)):
            if states[i] == state:
                current_period += 1
            elif current_period > 0:
                regime_periods.append(current_period)
                current_period = 0
        if current_period > 0:
            regime_periods.append(current_period)
            
        if regime_periods:
            avg_duration = np.mean(regime_periods)
            print(f"  Avg duration: {avg_duration:.1f} periods")
        print()

def plot_stock_analysis(stock_data, returns, states_returns, states_vol, 
                       states_combined, hmm_returns, hmm_vol, hmm_combined):
    """Create comprehensive plots of the analysis"""
    
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Stock price with returns-based regimes
    ax1 = plt.subplot(3, 2, 1)
    plt.plot(stock_data.index, stock_data['Close'], 'k-', linewidth=1, label='Close Price')
    
    # Color background based on regime
    for i in range(len(states_returns)-1):
        if states_returns[i] == 0:
            plt.axvspan(stock_data.index[i], stock_data.index[i+1], 
                       alpha=0.3, color='red', label='Regime 0' if i == 0 else "")
        else:
            plt.axvspan(stock_data.index[i], stock_data.index[i+1], 
                       alpha=0.3, color='blue', label='Regime 1' if i == 0 else "")
    
    plt.title(f'{stock_data.index[0].year}-{stock_data.index[-1].year} Stock Price with Returns Regimes')
    plt.ylabel('Price ($)')
    plt.legend()
    
    # Plot 2: Returns with regimes
    ax2 = plt.subplot(3, 2, 2)
    colors_returns = ['red' if s == 0 else 'blue' for s in states_returns]
    plt.scatter(stock_data.index, returns, c=colors_returns, s=10, alpha=0.6)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.title('Log Returns with HMM Regimes')
    plt.ylabel('Log Returns')
    
    # Plot 3: Volatility with regimes
    ax3 = plt.subplot(3, 2, 3)
    colors_vol = ['red' if s == 0 else 'blue' for s in states_vol]
    plt.scatter(stock_data.index, stock_data['Volatility'], c=colors_vol, s=10, alpha=0.6)
    plt.title('Volatility with HMM Regimes')
    plt.ylabel('Volatility')
    
    # Plot 4: RSI
    ax4 = plt.subplot(3, 2, 4)
    plt.plot(stock_data.index, stock_data['RSI'], 'g-', alpha=0.7)
    plt.axhline(y=70, color='r', linestyle='--', alpha=0.5, label='Overbought (70)')
    plt.axhline(y=30, color='g', linestyle='--', alpha=0.5, label='Oversold (30)')
    plt.title('RSI Indicator')
    plt.ylabel('RSI')
    plt.legend()
    
    # Plot 5: Log likelihood convergence
    ax5 = plt.subplot(3, 2, 5)
    plt.plot(hmm_returns.log_likelihood_history, label='Returns HMM')
    plt.plot(hmm_vol.log_likelihood_history, label='Volatility HMM')
    plt.plot(hmm_combined.log_likelihood_history, label='Combined HMM')
    plt.title('Log Likelihood Convergence')
    plt.xlabel('Iteration')
    plt.ylabel('Log Likelihood')
    plt.legend()
    
    # Plot 6: Regime comparison
    ax6 = plt.subplot(3, 2, 6)
    plt.plot(states_returns, 'r-', alpha=0.7, label='Returns Regimes')
    plt.plot(states_vol, 'b-', alpha=0.7, label='Volatility Regimes')
    plt.plot(states_combined + 0.1, 'g-', alpha=0.7, label='Combined Regimes (+0.1)')
    plt.title('Regime Comparison')
    plt.ylabel('Regime State')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print model parameters
    print("\n" + "="*50)
    print("MODEL PARAMETERS SUMMARY")
    print("="*50)
    
    print("\nReturns HMM Parameters:")
    params_returns = hmm_returns.get_parameters()
    print(f"Means: {params_returns['means']}")
    print(f"Variances: {params_returns['variances']}")
    print(f"Transition Matrix:\n{params_returns['transition_matrix']}")
    
    print("\nVolatility HMM Parameters:")
    params_vol = hmm_vol.get_parameters()
    print(f"Means: {params_vol['means']}")
    print(f"Variances: {params_vol['variances']}")
    print(f"Transition Matrix:\n{params_vol['transition_matrix']}")

def trading_strategy_backtest(stock_data, states, lookforward_days=5):
    """Simple backtest of a regime-based trading strategy"""
    
    returns = stock_data['Log_Returns'].values
    prices = stock_data['Close'].values
    
    # Simple strategy: Buy when in low volatility regime, sell when in high volatility regime
    # Assuming state 0 is low volatility, state 1 is high volatility
    positions = np.zeros(len(states))
    portfolio_returns = np.zeros(len(states))
    
    # Start with no position
    position = 0  # 0: out of market, 1: long
    
    for i in range(len(states)-1):
        current_state = states[i]
        
        # Trading logic
        if current_state == 0 and position == 0:  # Low volatility regime, not positioned
            # Buy
            position = 1
            positions[i] = 1
        elif current_state == 1 and position == 1:  # High volatility regime, positioned
            # Sell
            position = 0
            positions[i] = 0
        else:
            positions[i] = position
        
        # Calculate portfolio returns
        if position == 1:
            portfolio_returns[i] = returns[i]
        else:
            portfolio_returns[i] = 0
    
    # Calculate cumulative returns
    buy_hold_returns = np.cumsum(returns)
    strategy_returns = np.cumsum(portfolio_returns)
    
    # Calculate performance metrics
    total_return_bh = np.exp(np.sum(returns)) - 1
    total_return_strat = np.exp(np.sum(portfolio_returns)) - 1
    
    volatility_bh = np.std(returns) * np.sqrt(252)
    volatility_strat = np.std(portfolio_returns) * np.sqrt(252)
    
    sharpe_bh = (np.mean(returns) * 252) / (volatility_bh) if volatility_bh > 0 else 0
    sharpe_strat = (np.mean(portfolio_returns) * 252) / (volatility_strat) if volatility_strat > 0 else 0
    
    print("\n" + "="*50)
    print("TRADING STRATEGY BACKTEST")
    print("="*50)
    print(f"Buy & Hold Total Return: {total_return_bh:.2%}")
    print(f"Strategy Total Return: {total_return_strat:.2%}")
    print(f"Buy & Hold Sharpe Ratio: {sharpe_bh:.3f}")
    print(f"Strategy Sharpe Ratio: {sharpe_strat:.3f}")
    print(f"Strategy Volatility: {volatility_strat:.2%}")
    print(f"Time in Market: {np.mean(positions):.2%}")
    
    # Plot performance
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(stock_data.index, np.exp(buy_hold_returns), 'b-', label='Buy & Hold')
    plt.plot(stock_data.index, np.exp(strategy_returns), 'r-', label='Regime Strategy')
    plt.plot(stock_data.index, positions, 'g-', alpha=0.3, label='Position (Right Scale)')
    plt.title('Strategy Performance vs Buy & Hold')
    plt.ylabel('Cumulative Return')
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(stock_data.index, states, 'k-', linewidth=2)
    plt.title('Regime States Over Time')
    plt.ylabel('Regime State')
    plt.xlabel('Date')
    
    plt.tight_layout()
    plt.show()
    
    return portfolio_returns, positions

if __name__ == "__main__":
    # Test on Apple stock
    results = test_hmm_on_stock_data(ticker='AAPL', years=3)
    
    stock_data, hmm_returns, hmm_vol, hmm_combined, states_returns, states_vol, states_combined = results
    
    # Backtest trading strategy
    portfolio_returns, positions = trading_strategy_backtest(stock_data, states_returns)
    
    # Test on multiple stocks
    print("\n" + "="*50)
    print("COMPARISON ACROSS DIFFERENT STOCKS")
    print("="*50)
    
    stocks = ['MSFT', 'GOOGL', 'TSLA', 'SPY']
    for stock in stocks:
        try:
            print(f"\nTesting {stock}...")
            test_hmm_on_stock_data(ticker=stock, years=2)
        except Exception as e:
            print(f"Error testing {stock}: {e}")