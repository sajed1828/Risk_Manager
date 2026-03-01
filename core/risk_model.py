import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from scipy.stats import norm


class Risk:
    def __init__(self, weights=None, frequency=252):
        self.frequency = frequency

        # Load data
        self.price = self._load_data()
        self.returns = self._compute_returns()
        N = len(self.returns.columns)

        # Weights
        if weights is None:
            self.weights = np.ones(N) / N
        else:
            self.weights = np.array(weights)

        # Covariance matrix
        self.cov_matrix = self._covariance_matrix()

    def _compute_returns(self):
        return np.log(self.price / self.price.shift(1)).dropna()

    def _covariance_matrix(self):
        return self.returns.cov() * self.frequency

    def _volatility(self):
        port_var = self.weights.T @ self.cov_matrix.values @ self.weights
        return np.sqrt(port_var)

    def _VaR(self, confidence=0.95):
        sigma = self._volatility()
        return sigma * norm.ppf(confidence)

    def _risk_contribution(self):
        port_std = self._volatility()
        marginal = self.cov_matrix.values @ self.weights
        contribution = self.weights * marginal / port_std
        return pd.Series(contribution, index=self.returns.columns)

