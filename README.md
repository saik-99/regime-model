This project implements a regime-switching model that estimates market states (regimes) and computes likelihood-based probabilities to predict directional movements in derivative instruments.

The model captures transitions between different market regimes — such as bullish, bearish, or neutral — and uses statistical inference to anticipate price behavior under changing volatility and macro conditions.

⚙️ Key Features

Regime Detection:
Identifies latent market states using a probabilistic framework (e.g., Hidden Markov Model or Gaussian Mixture Model).

Likelihood Estimation:
Computes the probability of regime transitions based on historical market data.

Directional Prediction:
Predicts the next movement (up/down) in derivatives based on the current regime’s characteristics.

Volatility Sensitivity:
Integrates implied volatility or VIX-type indicators for improved sensitivity to derivative pricing shifts.

Visualization:
Plots regime probabilities, predicted trends, and confidence intervals over time.

Python lib:

pandas, numpy – Data processing

hmmlearn / scikit-learn – Regime modeling

matplotlib, seaborn – Visualization

(Optional) QuantConnect or yfinance – Market data integration

# Clone the repository
git clone https://github.com/saik-99/regime-model.git
cd regime-model

# Install dependencies
pip install -r requirements.txt

# Run the main script
python main.py
