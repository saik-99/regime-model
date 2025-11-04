# hmm_basic.py
import numpy as np
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BasicHMM:
    def __init__(self, n_states=2):
        self.n_states = n_states
        self.transition_matrix = None
        self.means = None
        self.variances = None
        self.initial_probs = None
        self.log_likelihood_history = []
        
    def initialize_parameters(self, data):
        """Random initialization of HMM parameters"""
        n = len(data)
        # Transition matrix - each row should sum to 1
        self.transition_matrix = np.random.dirichlet(
            np.ones(self.n_states), size=self.n_states
        )
        # Initialize means spread across data range
        self.means = np.linspace(data.min(), data.max(), self.n_states)
        # Initialize variances based on overall variance
        self.variances = np.ones(self.n_states) * data.var()
        # Uniform initial state probabilities
        self.initial_probs = np.ones(self.n_states) / self.n_states
        
    def _compute_emission_probabilities(self, data):
        """Compute emission probabilities for each state and observation"""
        n_observations = len(data)
        emission_probs = np.zeros((n_observations, self.n_states))
        
        for state in range(self.n_states):
            # Gaussian emission probabilities
            emission_probs[:, state] = stats.norm.pdf(
                data, loc=self.means[state], scale=np.sqrt(self.variances[state])
            )
            
            # Avoid numerical underflow by replacing very small values
            emission_probs[emission_probs[:, state] < 1e-20, state] = 1e-20
            
        return emission_probs
    
    def forward_backward(self, data):
        """
        Implement forward-backward algorithm
        Returns: (alpha, beta, gamma, xi, log_likelihood)
        """
        n_observations = len(data)
        emission_probs = self._compute_emission_probabilities(data)
        
        # Forward pass (alpha)
        alpha = np.zeros((n_observations, self.n_states))
        scale_factors = np.zeros(n_observations)
        
        # Initialize alpha
        alpha[0] = self.initial_probs * emission_probs[0]
        scale_factors[0] = np.sum(alpha[0])
        alpha[0] /= scale_factors[0]  # Scale to prevent underflow
        
        # Forward recursion
        for t in range(1, n_observations):
            for j in range(self.n_states):
                alpha[t, j] = emission_probs[t, j] * np.sum(
                    alpha[t-1] * self.transition_matrix[:, j]
                )
            scale_factors[t] = np.sum(alpha[t])
            alpha[t] /= scale_factors[t]  # Scaling
            
        # Compute log likelihood
        log_likelihood = np.sum(np.log(scale_factors))
        
        # Backward pass (beta)
        beta = np.zeros((n_observations, self.n_states))
        beta[-1] = 1.0  # Initialize last time step
        
        # Backward recursion
        for t in range(n_observations-2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = np.sum(
                    beta[t+1] * emission_probs[t+1] * self.transition_matrix[i, :]
                )
            beta[t] /= scale_factors[t]  # Use same scale factors
        
        # Compute gamma (state probabilities at each time)
        gamma = alpha * beta
        # Normalize gamma
        gamma_sum = np.sum(gamma, axis=1, keepdims=True)
        gamma = gamma / gamma_sum
        
        # Compute xi (transition probabilities between consecutive time steps)
        xi = np.zeros((n_observations-1, self.n_states, self.n_states))
        for t in range(n_observations-1):
            for i in range(self.n_states):
                for j in range(self.n_states):
                    xi[t, i, j] = (
                        alpha[t, i] * 
                        self.transition_matrix[i, j] * 
                        emission_probs[t+1, j] * 
                        beta[t+1, j]
                    )
            # Normalize xi for this time step
            xi[t] /= np.sum(xi[t])
        
        return alpha, beta, gamma, xi, log_likelihood
    
    def baum_welch(self, data, max_iter=100, tolerance=1e-6):
        """
        EM algorithm for HMM parameter estimation
        """
        n_observations = len(data)
        prev_log_likelihood = -float('inf')
        
        # Initialize parameters if not already done
        if self.transition_matrix is None:
            self.initialize_parameters(data)
        
        logger.info("Starting Baum-Welch algorithm...")
        
        for iteration in range(max_iter):
            # E-step: Forward-backward algorithm
            alpha, beta, gamma, xi, log_likelihood = self.forward_backward(data)
            
            # Store log likelihood for convergence check
            self.log_likelihood_history.append(log_likelihood)
            
            # Check convergence
            likelihood_change = log_likelihood - prev_log_likelihood
            if iteration > 0 and abs(likelihood_change) < tolerance:
                logger.info(f"Converged after {iteration} iterations")
                break
                
            prev_log_likelihood = log_likelihood
            
            # M-step: Update parameters
            
            # Update initial probabilities
            self.initial_probs = gamma[0] / np.sum(gamma[0])
            
            # Update transition matrix
            for i in range(self.n_states):
                for j in range(self.n_states):
                    numerator = np.sum(xi[:, i, j])
                    denominator = np.sum(gamma[:-1, i])
                    if denominator > 0:
                        self.transition_matrix[i, j] = numerator / denominator
                    else:
                        self.transition_matrix[i, j] = 1.0 / self.n_states
            
            # Ensure transition matrix rows sum to 1
            self.transition_matrix = self.transition_matrix / \
                                   self.transition_matrix.sum(axis=1, keepdims=True)
            
            # Update means
            for j in range(self.n_states):
                numerator = np.sum(gamma[:, j] * data)
                denominator = np.sum(gamma[:, j])
                if denominator > 0:
                    self.means[j] = numerator / denominator
                else:
                    self.means[j] = np.mean(data)
            
            # Update variances
            for j in range(self.n_states):
                numerator = np.sum(gamma[:, j] * (data - self.means[j])**2)
                denominator = np.sum(gamma[:, j])
                if denominator > 0:
                    self.variances[j] = numerator / denominator
                else:
                    self.variances[j] = np.var(data)
                
                # Ensure variance is positive
                self.variances[j] = max(self.variances[j], 1e-6)
            
            if iteration % 10 == 0:
                logger.info(f"Iteration {iteration}, Log Likelihood: {log_likelihood:.4f}")
        
        logger.info(f"Final log likelihood: {log_likelihood:.4f}")
        return gamma, log_likelihood
    
    def viterbi(self, data):
        """
        Viterbi algorithm for finding the most likely state sequence
        """
        n_observations = len(data)
        emission_probs = self._compute_emission_probabilities(data)
        
        # Initialize Viterbi matrices
        delta = np.zeros((n_observations, self.n_states))
        psi = np.zeros((n_observations, self.n_states), dtype=int)
        
        # Initialization
        delta[0] = self.initial_probs * emission_probs[0]
        delta[0] /= np.sum(delta[0])  # Scale
        
        # Recursion
        for t in range(1, n_observations):
            for j in range(self.n_states):
                probabilities = delta[t-1] * self.transition_matrix[:, j]
                psi[t, j] = np.argmax(probabilities)
                delta[t, j] = probabilities[psi[t, j]] * emission_probs[t, j]
            
            # Scaling to prevent underflow
            delta[t] /= np.sum(delta[t])
        
        # Backtracking
        states = np.zeros(n_observations, dtype=int)
        states[-1] = np.argmax(delta[-1])
        
        for t in range(n_observations-2, -1, -1):
            states[t] = psi[t+1, states[t+1]]
        
        return states
    
    def predict_regimes(self, data):
        """Predict the most likely regime sequence using Viterbi algorithm"""
        return self.viterbi(data)
    
    def get_parameters(self):
        """Return current model parameters"""
        return {
            'transition_matrix': self.transition_matrix,
            'means': self.means,
            'variances': self.variances,
            'initial_probs': self.initial_probs
        }
    
    def simulate(self, n_observations):
        """Simulate data from the HMM"""
        if self.transition_matrix is None:
            raise ValueError("Model not trained. Call baum_welch first.")
        
        states = np.zeros(n_observations, dtype=int)
        observations = np.zeros(n_observations)
        
        # Initial state
        states[0] = np.random.choice(self.n_states, p=self.initial_probs)
        observations[0] = np.random.normal(
            self.means[states[0]], np.sqrt(self.variances[states[0]])
        )
        
        # Generate sequence
        for t in range(1, n_observations):
            states[t] = np.random.choice(
                self.n_states, p=self.transition_matrix[states[t-1]]
            )
            observations[t] = np.random.normal(
                self.means[states[t]], np.sqrt(self.variances[states[t]])
            )
        
        return observations, states