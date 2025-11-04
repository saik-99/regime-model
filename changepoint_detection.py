# changepoint_detection.py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import List, Tuple, Dict, Any
import logging

# Import the provided Bayesian modules
from bayesian_models import offline_changepoint_detection, online_changepoint_detection
from priors import const_prior, geom_prior
from offline_likelihoods import StudentT, FullCovarianceLikelihood, IndepentFeaturesLikelihood
from online_likelihoods import StudentT as OnlineStudentT, MultivariateT
from hazard_functions import constant_hazard

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BayesianChangepointDetector:
    """
    Comprehensive Bayesian changepoint detection using the provided modules
    """
    
    def __init__(self, method: str = "offline"):
        """
        Initialize the changepoint detector
        
        Parameters:
        method: "offline" or "online" detection
        """
        self.method = method
        self.results = {}
        self.detected_changepoints = []
        
    def offline_detection(self, data: np.ndarray, 
                         prior_type: str = "const",
                         likelihood_type: str = "student_t",
                         p: float = 0.01,
                         truncate: int = -40) -> Dict[str, Any]:
        """
        Perform offline changepoint detection
        
        Parameters:
        data: time series data
        prior_type: type of prior ("const" or "geom")
        likelihood_type: type of likelihood ("student_t", "full_cov", "indep_features")
        p: prior probability parameter
        truncate: truncation parameter for computational efficiency
        """
        logger.info("Starting offline Bayesian changepoint detection...")
        
        # Select prior function
        if prior_type == "const":
            prior_func = lambda t: const_prior(t, p=p)
        elif prior_type == "geom":
            prior_func = lambda t: geom_prior(t, p=p)
        else:
            raise ValueError(f"Unknown prior type: {prior_type}")
        
        # Select likelihood class
        if likelihood_type == "student_t":
            likelihood_class = StudentT()
        elif likelihood_type == "full_cov":
            likelihood_class = FullCovarianceLikelihood()
        elif likelihood_type == "indep_features":
            likelihood_class = IndepentFeaturesLikelihood()
        else:
            raise ValueError(f"Unknown likelihood type: {likelihood_type}")
        
        # Perform detection
        Q, P, Pcp = offline_changepoint_detection(
            data, prior_func, likelihood_class, truncate=truncate
        )
        
        # Store results
        self.results = {
            'Q': Q,  # Log-likelihood of data
            'P': P,  # Segment log-likelihoods
            'Pcp': Pcp,  # Changepoint probabilities
            'method': 'offline',
            'prior_type': prior_type,
            'likelihood_type': likelihood_type
        }
        
        # Extract changepoints
        self._extract_offline_changepoints(Pcp)
        
        return self.results
    
    def online_detection(self, data: np.ndarray,
                        hazard_lambda: float = 100,
                        likelihood_type: str = "student_t",
                        **likelihood_params) -> Dict[str, Any]:
        """
        Perform online changepoint detection
        
        Parameters:
        data: time series data
        hazard_lambda: parameter for constant hazard function
        likelihood_type: type of likelihood ("student_t" or "multivariate_t")
        likelihood_params: parameters for likelihood class
        """
        logger.info("Starting online Bayesian changepoint detection...")
        
        # Define hazard function
        hazard_func = lambda r: constant_hazard(hazard_lambda, r)
        
        # Select likelihood class
        if likelihood_type == "student_t":
            likelihood_class = OnlineStudentT(**likelihood_params)
        elif likelihood_type == "multivariate_t":
            likelihood_class = MultivariateT(**likelihood_params)
        else:
            raise ValueError(f"Unknown likelihood type: {likelihood_type}")
        
        # Perform detection
        R, maxes = online_changepoint_detection(data, hazard_func, likelihood_class)
        
        # Store results
        self.results = {
            'R': R,  # Growth probabilities
            'maxes': maxes,  # Most probable run lengths
            'method': 'online',
            'hazard_lambda': hazard_lambda,
            'likelihood_type': likelihood_type
        }
        
        # Extract changepoints
        self._extract_online_changepoints(maxes)
        
        return self.results
    
    def _extract_offline_changepoints(self, Pcp: np.ndarray, threshold: float = 0.5):
        """Extract changepoints from offline detection results"""
        n = Pcp.shape[1] + 1
        
        # For simplicity, take the most probable changepoint configuration
        # In practice, you might want to sample from the posterior
        max_prob_idx = np.unravel_index(np.argmax(Pcp), Pcp.shape)
        
        if Pcp[max_prob_idx] > np.log(threshold):
            changepoint_time = max_prob_idx[1]
            self.detected_changepoints = [changepoint_time]
            logger.info(f"Detected changepoint at time {changepoint_time}")
        else:
            self.detected_changepoints = []
            logger.info("No significant changepoints detected")
    
    def _extract_online_changepoints(self, maxes: np.ndarray, threshold: int = 5):
        """Extract changepoints from online detection results"""
        # Look for significant drops in run length (reset to 0)
        changepoints = []
        
        for t in range(1, len(maxes)):
            if maxes[t] < maxes[t-1] - threshold:
                changepoints.append(t)
        
        self.detected_changepoints = changepoints
        logger.info(f"Detected {len(changepoints)} changepoints: {changepoints}")
    
    def detect(self, data: np.ndarray, **kwargs) -> List[int]:
        """
        Main detection method - chooses offline or online based on initialization
        """
        if self.method == "offline":
            self.offline_detection(data, **kwargs)
        else:
            self.online_detection(data, **kwargs)
        
        return self.detected_changepoints
    
    def plot_results(self, data: np.ndarray, title: str = "Changepoint Detection"):
        """Plot the detection results"""
        if not self.results:
            logger.warning("No results to plot. Run detection first.")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot 1: Original data with detected changepoints
        axes[0].plot(data, 'b-', alpha=0.7, linewidth=1, label='Data')
        
        # Mark changepoints
        for cp in self.detected_changepoints:
            if cp < len(data):
                axes[0].axvline(x=cp, color='red', linestyle='--', 
                               alpha=0.8, label='Changepoint' if cp == self.detected_changepoints[0] else "")
        
        axes[0].set_title(f'{title} - Data with Changepoints')
        axes[0].set_ylabel('Value')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Method-specific visualization
        if self.method == "offline" and 'Pcp' in self.results:
            # Plot changepoint probabilities
            Pcp = self.results['Pcp']
            if Pcp.shape[0] > 0:
                max_probs = np.max(Pcp, axis=0)
                axes[1].plot(range(len(max_probs)), np.exp(max_probs), 'g-')
                axes[1].set_title('Changepoint Probabilities (Max over configurations)')
                axes[1].set_ylabel('Probability')
                axes[1].set_xlabel('Time')
                axes[1].grid(True, alpha=0.3)
        
        elif self.method == "online" and 'maxes' in self.results:
            # Plot run length probabilities
            maxes = self.results['maxes']
            axes[1].plot(maxes, 'purple', linewidth=1)
            axes[1].set_title('Most Probable Run Length')
            axes[1].set_ylabel('Run Length')
            axes[1].set_xlabel('Time')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_regime_segments(self, data_length: int) -> List[Tuple[int, int]]:
        """
        Get the segments between changepoints
        Returns list of (start, end) tuples for each regime
        """
        if not self.detected_changepoints:
            return [(0, data_length - 1)]
        
        segments = []
        start = 0
        
        # Sort changepoints and add the end of data
        changepoints = sorted(self.detected_changepoints) + [data_length]
        
        for cp in changepoints:
            segments.append((start, cp - 1))
            start = cp
        
        return segments

class FinancialChangepointDetector(BayesianChangepointDetector):
    """
    Specialized changepoint detector for financial time series
    """
    
    def __init__(self, method: str = "offline"):
        super().__init__(method)
        self.returns_data = None
        
    def prepare_financial_data(self, prices: np.ndarray) -> np.ndarray:
        """Prepare financial data by calculating log returns"""
        self.returns_data = np.log(prices[1:] / prices[:-1])
        return self.returns_data
    
    def detect_volatility_changepoints(self, prices: np.ndarray, 
                                     window: int = 20,
                                     **kwargs) -> List[int]:
        """
        Detect changepoints in volatility regimes
        """
        # Calculate rolling volatility
        returns = self.prepare_financial_data(prices)
        volatility = pd.Series(returns).rolling(window=window).std().dropna().values
        
        # Detect changepoints in volatility
        return self.detect(volatility, **kwargs)
    
    def detect_return_regime_changepoints(self, prices: np.ndarray,
                                        **kwargs) -> List[int]:
        """
        Detect changepoints in return regimes
        """
        returns = self.prepare_financial_data(prices)
        return self.detect(returns, **kwargs)
    
    def analyze_regimes(self, prices: np.ndarray, 
                       changepoints: List[int]) -> Dict[str, Any]:
        """
        Analyze characteristics of each regime
        """
        returns = self.prepare_financial_data(prices)
        segments = self.get_regime_segments(len(returns))
        
        regime_stats = {}
        
        for i, (start, end) in enumerate(segments):
            if end > start:  # Valid segment
                regime_returns = returns[start:end]
                
                regime_stats[f"regime_{i}"] = {
                    'start_idx': start,
                    'end_idx': end,
                    'duration': end - start + 1,
                    'mean_return': np.mean(regime_returns),
                    'volatility': np.std(regime_returns),
                    'sharpe_ratio': np.mean(regime_returns) / np.std(regime_returns) if np.std(regime_returns) > 0 else 0,
                    'min_return': np.min(regime_returns),
                    'max_return': np.max(regime_returns)
                }
        
        return regime_stats

# Example usage and testing
def test_changepoint_detection():
    """Test the changepoint detection on synthetic data"""
    np.random.seed(42)
    
    # Generate synthetic data with known changepoints
    n_points = 500
    data = np.concatenate([
        np.random.normal(0, 1, 100),      # Regime 1: mean=0, std=1
        np.random.normal(2, 1.5, 150),    # Regime 2: mean=2, std=1.5
        np.random.normal(-1, 0.5, 150),   # Regime 3: mean=-1, std=0.5
        np.random.normal(1, 2, 100)       # Regime 4: mean=1, std=2
    ])
    
    true_changepoints = [100, 250, 400]
    
    print("Testing Offline Changepoint Detection...")
    offline_detector = BayesianChangepointDetector(method="offline")
    detected_offline = offline_detector.detect(data, prior_type="geom", p=0.01)
    
    print(f"True changepoints: {true_changepoints}")
    print(f"Detected changepoints (offline): {detected_offline}")
    offline_detector.plot_results(data, "Offline Changepoint Detection")
    
    print("\nTesting Online Changepoint Detection...")
    online_detector = BayesianChangepointDetector(method="online")
    detected_online = online_detector.detect(data, hazard_lambda=100)
    
    print(f"Detected changepoints (online): {detected_online}")
    online_detector.plot_results(data, "Online Changepoint Detection")
    
    return offline_detector, online_detector, data

def test_financial_changepoint_detection():
    """Test on synthetic financial data"""
    np.random.seed(42)
    
    # Generate synthetic price data with volatility regimes
    n_days = 1000
    prices = [100]
    
    # Different volatility regimes
    volatilities = [0.01, 0.05, 0.02, 0.08]
    regime_lengths = [200, 300, 250, 250]
    true_changepoints = [200, 500, 750]
    
    current_price = 100
    for vol, length in zip(volatilities, regime_lengths):
        for _ in range(length):
            returns = np.random.normal(0.0001, vol)
            current_price *= np.exp(returns)
            prices.append(current_price)
    
    prices = np.array(prices)
    
    print("Testing Financial Changepoint Detection...")
    financial_detector = FinancialChangepointDetector(method="offline")
    
    # Detect volatility changepoints
    volatility_cps = financial_detector.detect_volatility_changepoints(
        prices, prior_type="geom", p=0.01
    )
    
    print(f"True volatility changepoints: {true_changepoints}")
    print(f"Detected volatility changepoints: {volatility_cps}")
    
    # Analyze regimes
    regime_stats = financial_detector.analyze_regimes(prices, volatility_cps)
    
    print("\nRegime Statistics:")
    for regime, stats in regime_stats.items():
        print(f"{regime}: Duration={stats['duration']} days, "
              f"Volatility={stats['volatility']:.4f}, "
              f"Sharpe={stats['sharpe_ratio']:.4f}")
    
    # Plot results
    plt.figure(figsize=(12, 10))
    
    # Plot prices with regimes
    plt.subplot(3, 1, 1)
    plt.plot(prices, 'b-', linewidth=1)
    for cp in volatility_cps:
        if cp < len(prices):
            plt.axvline(x=cp, color='red', linestyle='--', alpha=0.7)
    plt.title('Price Series with Detected Regimes')
    plt.ylabel('Price')
    plt.grid(True, alpha=0.3)
    
    # Plot returns
    plt.subplot(3, 1, 2)
    returns = financial_detector.prepare_financial_data(prices)
    plt.plot(returns, 'g-', alpha=0.7, linewidth=1)
    plt.title('Log Returns')
    plt.ylabel('Returns')
    plt.grid(True, alpha=0.3)
    
    # Plot volatility
    plt.subplot(3, 1, 3)
    volatility = pd.Series(returns).rolling(window=20).std()
    plt.plot(volatility, 'orange', linewidth=1)
    plt.title('Rolling Volatility (20-day)')
    plt.ylabel('Volatility')
    plt.xlabel('Time')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return financial_detector, prices, regime_stats

if __name__ == "__main__":
    # Test basic changepoint detection
    offline_det, online_det, data = test_changepoint_detection()
    
    # Test financial changepoint detection
    financial_det, prices, stats = test_financial_changepoint_detection()