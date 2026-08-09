import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from scipy.stats import norm


class Risk:
    def __init__(self, df, weights=None, frequency=252):
        self.frequency = frequency

        # Load data
        self.returns = self._compute_returns(df)
        N = len(self.returns.columns)

        # Weights
        if weights is None:
            self.weights = np.ones(N) / N
        else:
            self.weights = np.array(weights)

        # Covariance matrix
        self.cov_matrix = self._covariance_matrix()

    @staticmethod
    def _compute_returns(df):
        return np.log(df / df.shift(1)).dropna()
    
    @staticmethod
    def _covariance_matrix(df):
        returns = np.log(df / df.shift(1)).dropna()
        return returns.cov() * 252  # Assuming 252 trading days in a year
    
    @staticmethod
    def _volatility(df):
        cov_matrix = Risk._covariance_matrix(df)
        weights = np.ones(len(cov_matrix.columns)) / len(cov_matrix.columns)
        port_var = weights.T @ cov_matrix.values @ weights
        return np.sqrt(port_var)
    
    @staticmethod
    def _VaR(df, confidence=0.95):
        sigma = Risk._volatility(df)
        return sigma * norm.ppf(confidence)
    
    @staticmethod
    def _risk_contribution(df):
        port_std = Risk._volatility(df)
        cov_matrix = Risk._covariance_matrix(df)
        weights = np.ones(len(cov_matrix.columns)) / len(cov_matrix.columns)
        marginal = cov_matrix.values @ weights
        contribution = weights * marginal / port_std if port_std > 0 else np.zeros_like(weights)
        return pd.Series(contribution, index=cov_matrix.columns)
    
    @staticmethod
    def colpute_all_risk_manager(df_sym):
        df_sym = df_sym.copy()
        df_sym['Volatility'] = Risk._volatility(df_sym)
        df_sym['VaR'] = Risk._VaR(df_sym)
        df_sym['returns'] = df_sym['close'].pct_change()

        #df_sym['Risk_Contribution'] = Risk._risk_contribution(df_sym)
        return df_sym.drop(columns=['close', 'open', 'high', 'low', 'volume'], errors='ignore')
