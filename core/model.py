from typing import Tuple
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

import numpy as np
import pandas as pd
import torch as t

class genlenDataset(Dataset):
    def __init__(self, df: pd.DataFrame, FEATURE_COLUMNS: list[str], qel_len: int):
        self.qel_len = qel_len
        self.scaler = MinMaxScaler()

        data = df[FEATURE_COLUMNS].replace((np.inf, -np.inf), np.nan).fillna(method="ffill").fillna(method="bfill")
        scaled = self.scaler.fit_transform(data.values.astype(np.float32))

        close_idx = FEATURE_COLUMNS.index('close')
        
        self.target = scaled[:, close_idx].astype(np.float32)
        self.data = scaled.astype(np.float32)
        self.num_features = len(FEATURE_COLUMNS)

    def __len__(self):
        return len(self.data) - self.qel_len

    def __getitem__(self, idx):
        X = self.data[idx: idx + self.qel_len].reshape(-1)
        y = self.target[idx + self.qel_len]
        return t.tensor(X, dtype=t.float32), t.tensor(y, dtype=t.float32)

class NBeatsBlock(t.nn.Module):
    def __init__(self,
                input_size: int,
                theta_size: int,
                basis_function: t.nn.Module,
                layers: int = 4,
                layer_size: int = 256):
        super().__init__()

        self.layers = t.nn.ModuleList([t.nn.Linear(in_features=input_size, out_features=layer_size)] + 
                                      [t.nn.Linear(in_features=layer_size, out_features=layer_size) for _ in range(layers - 1)])

        self.basis_parameters = t.nn.Linear(in_features=input_size, out_features=theta_size)

        self.basis_function = basis_function

    
    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        # x: (batch, input_size)
        x = x.view(x.size(0), -1)
        block_input = x
        for layer in self.layers:
            block_input = t.relu(layer(block_input))
        theta = self.basis_parameters(block_input)
        # basis_function returns (backcast, forecast)
        return self.basis_function(theta)

class NBeats(t.nn.Module):
    def __init__(self, blocks: t.nn.ModuleList, input_size: int, forecast_size: int):
        super().__init__()
        self.blocks = blocks
        self.input_size = input_size
        self.forecast_size = forecast_size

    def forward(self, x: t.Tensor, input_mask: t.Tensor = None) -> t.Tensor:

        if input_mask is None:
            input_mask = t.ones_like(x)
        
        residuals = x
        forecast = t.tensor([], dtype=t.float32)
        for block in self.blocks:
            block_forecast = block(residuals)
            forecast = t.cat([forecast, block_forecast], dim=1)
            residuals = (residuals - block_forecast ) * input_mask
        return forecast   

class GenericBasis(t.nn.Module):
    def __init__(self, backcast_size: int, forecast_size: int):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
    
    def forward(self, theta: t.Tensor) -> Tuple[t.Tensor, t.Tensor]:
        backcast = theta[:, :self.backcast_size]
        forecast = theta[:, -self.forecast_size:]
        return backcast, forecast

class TrendBasis(t.nn.Module):
    def __init__(self, degree_of_polynomial: int, backcast_size: int, forecast_size: int):
        super().__init__()
        self.polynomial_size = degree_of_polynomial + 1  # degree + constant
        # time vectors normalized [0,1]
        backcast_time = np.vstack([np.power(np.arange(backcast_size, dtype=np.float32) / max(backcast_size - 1, 1), i)
                                   for i in range(self.polynomial_size)])  # shape (poly, backcast_size)
        forecast_time = np.vstack([np.power(np.arange(forecast_size, dtype=np.float32) / max(forecast_size - 1, 1), i)
                                   for i in range(self.polynomial_size)])  # shape (poly, forecast_size)

        self.register_buffer('backcast_time', t.tensor(backcast_time, dtype=t.float32))
        self.register_buffer('forecast_time', t.tensor(forecast_time, dtype=t.float32))

    def forward(self, theta: t.Tensor):
        # theta expected shape (batch, 2 * polynomial_size) or at least (batch, polynomial_size*2)
        # we assume first polynomial_size are for forecast, next polynomial_size for backcast (consistent with some variants)
        # to be flexible: we use the split by polynomial_size
        p = self.polynomial_size
        forecast_theta = theta[:, :p]
        backcast_theta = theta[:, p: p + p]
        backcast = t.einsum('bp,pt->bt', backcast_theta, self.backcast_time)
        forecast = t.einsum('bp,pt->bt', forecast_theta, self.forecast_time)
        return backcast, forecast


class SeasonalityBasis(t.nn.Module):
    def __init__(self, harmonics: int, backcast_size: int, forecast_size: int):
        super().__init__()
        # create harmonics 1..harmonics
        harmonics_arr = np.arange(1, harmonics + 1, dtype=np.float32)[None, :]  # shape (1, H)
        # build time grids normalized
        back_t = (np.arange(backcast_size, dtype=np.float32)[:, None] / max(backcast_size - 1, 1))  # (backcast_size, 1)
        fore_t = (np.arange(forecast_size, dtype=np.float32)[:, None] / max(forecast_size - 1, 1))  # (forecast_size, 1)

        backcast_grid_cos = np.cos(2.0 * np.pi * back_t @ harmonics_arr.T).T  # shape (H, backcast_size)
        backcast_grid_sin = np.sin(2.0 * np.pi * back_t @ harmonics_arr.T).T
        forecast_grid_cos = np.cos(2.0 * np.pi * fore_t @ harmonics_arr.T).T  # (H, forecast_size)
        forecast_grid_sin = np.sin(2.0 * np.pi * fore_t @ harmonics_arr.T).T

        self.register_buffer('backcast_cos_template', t.tensor(backcast_grid_cos, dtype=t.float32))
        self.register_buffer('backcast_sin_template', t.tensor(backcast_grid_sin, dtype=t.float32))
        self.register_buffer('forecast_cos_template', t.tensor(forecast_grid_cos, dtype=t.float32))
        self.register_buffer('forecast_sin_template', t.tensor(forecast_grid_sin, dtype=t.float32))

    def forward(self, theta: t.Tensor):
        # we expect theta to be concatenation: [forecast_cos, forecast_sin, backcast_cos, backcast_sin]
        # params_per_harmonic = H
        H = self.forecast_cos_template.shape[0]
        assert theta.shape[1] >= 4 * H, "theta must have at least 4*harmonics dims"
        p = H
        forecast_cos = t.einsum('bp,pt->bt', theta[:, :p], self.forecast_cos_template)
        forecast_sin = t.einsum('bp,pt->bt', theta[:, p:2 * p], self.forecast_sin_template)
        backcast_cos = t.einsum('bp,pt->bt', theta[:, 2 * p:3 * p], self.backcast_cos_template)
        backcast_sin = t.einsum('bp,pt->bt', theta[:, 3 * p:4 * p], self.backcast_sin_template)

        forecast = forecast_cos + forecast_sin
        backcast = backcast_cos + backcast_sin
        return backcast, forecast
