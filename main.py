from datetime import datetime
import time

import pandas as pd 
import numpy as np 
import os

import requests
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from core.alpha_zero_101 import Alpha_Zero
from core.alpha_core import alpha_factor
import logs
from dotenv import load_dotenv
from core.risk_model import Risk
from core.updata_dataset import update
from core.MQL5 import (connect_real_account,
                       execute_trade,
                       generate_signal)

from core.TFT import (QuantileLoss, 
                      TFT)

load_dotenv()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_env(Name):
    Return = os.getenv(Name)
    if Return is None:
        raise ValueError(f"the {Name} is not found")
    return Return

def train_model(dataloader, model, criterion, optimizer, epochs=1):
    model.train()
    total_loss = 0
    for _ in range(epochs):
      for x_train, y_train in dataloader:  
        x_train = {
            "inputs": x_train["inputs"].to(device),
            "identifier": x_train["identifier"].to(device)
        }
        y_train =  y_train.to(device)

        optimizer.zero_grad()
        output = model(x_train)[0]
        y = y_train.unsqueeze(1)[0]
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)

def predict_next(df, model, FEATURE_COLUMNS, scaler, seq_len=30):
    df = df[FEATURE_COLUMNS].copy()

    scaled = scaler.transform(df.values[-seq_len:])
    input_tensor = torch.tensor(scaled.reshape(1, -1), dtype=torch.float32).to(device)

    model.eval()
    with torch.no_grad():
        prediction = model(input_tensor).item()

    return prediction  

def get_latest_candles(symbol="BTCUSDT", interval="1m", limit=200):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    try:
        data = requests.get(url).json()
    except Exception as e:
        print("❌ Error fetching data:", e)
        return None

    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume', 
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])

    df = df.astype({
        'open': float, 'high': float, 'low': float,
        'close': float, 'volume': float
    })

    return df

def create_tft_dataset(df, seq_len=20, encode_len=15):
    data = df.values
    X = []
    identifiers = []
    y = []

    for i in range(len(data) - seq_len - 1):
        seq = data[i:i+seq_len]

        X.append(seq)

        # static feature (dummy)
        identifiers.append(np.zeros((seq_len, 1)))

        # target = next close price
        target = data[i+seq_len, 0]  # assuming close is column 0
        y.append(target)

    X = torch.tensor(np.array(X), dtype=torch.float32)
    identifiers = torch.tensor(np.array(identifiers), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32)

    return {
        "inputs": X,
        "identifier": identifiers
    }, y

class TFTDataset(Dataset):

    def __init__(self, data, targets):
        self.x = data["inputs"]
        self.id = data["identifier"]
        self.y = targets

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {
            "inputs": self.x[idx],
            "identifier": self.id[idx]
        }, self.y[idx]

criterion = torch.nn.MSELoss()
IR = 1e-5

predicted_price = []
actual_price = []


if __name__ == "__main__":
    update()
    logs

    data = pd.read_csv('dataset\\BITCOIN.csv')
    
    data = pd.DataFrame(data, columns=['close', 'high', 'low', 'open', 'volume'])
    df_alpha = Alpha_Zero.colpute_all_alpha_factors(data)
    df_risk = Risk.colpute_all_risk_manager(df_sym=data)
    df_ind = alpha_factor.ta_factor_indcators(df=data)

    df = pd.concat([data, df_risk, df_ind, df_alpha], axis=1)

    FEATURES = df.columns.tolist() 

    df = df[FEATURES]

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.sort_index(axis=1)
    print(df.columns.tolist())

    seq_len = 20  # input window length (time steps)

    batch_size = 32
    num_features = len(FEATURES)
    print('FEATURES:', FEATURES)
    print('Len_Features:',num_features)

    config = {
     "device": device,
     "batch_size": 32,

     "static_variables": 1,  
     "static_embedding_vocab_sizes": [1],

     "time_varying_categoical_variables": 0,

     "time_varying_real_variables_encoder": num_features,
     "time_varying_real_variables_decoder": num_features,

     "num_masked_series": 0,

     "lstm_hidden_dimension": 64,
     "lstm_layers": 2,
     "dropout": 0.1,

     "embedding_dim": 16,
     "attn_heads": 4,

     "num_quantiles": 3,
     "vailid_quantiles": [0.1, 0.5, 0.9],

     "seq_length": 20,
     "encode_length": 15
    }

    print("config time_varying_real_variables_encoder:", config["time_varying_real_variables_encoder"])
    print("config time_varying_real_variables_decoder:", config["time_varying_real_variables_decoder"])
    print("config time_varying_categoical_variables:", config["time_varying_categoical_variables"]) 
    print("config static_variables:", config["static_variables"])
    print("config embedding_dim:", config["embedding_dim"])
    print("config encode_length:", config["encode_length"])
    print("config seq_length:", config["seq_length"])

    scaler = MinMaxScaler()
    df[df.columns] = scaler.fit_transform(df[df.columns])
    dataset, y = create_tft_dataset(df, seq_len=seq_len)

    print(type(dataset))
    print(dataset.keys())

    model = TFT(config).to(device)

    x = {
    "inputs": dataset["inputs"].to(device),
    "identifier": dataset["identifier"].to(device)
    }

    print('X_dataset:', x)
    print("Shape of inputs:", x["inputs"].shape)

    optimizer = torch.optim.Adam(model.parameters(), lr=IR)

    dataset = TFTDataset(dataset, y)     
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # take one batch
    for X_batch, y_batch in dataloader:
        # X_batch: (batch, seq_len * num_features)

        X_batch = {
        "inputs": X_batch["inputs"].to(device),
        "identifier": X_batch["identifier"].to(device)
        }

        y_batch = y_batch.to(device)
        preds = model(X_batch)[0]  # (batch, forecast_size)

        print("inputs:", X_batch["inputs"].shape)
        print("identifier:", X_batch["identifier"].shape)
        print("y:", y_batch.shape)

        print("preds shape:", preds.shape)
        print("first preds:", preds[:3].detach().cpu().numpy().flatten())
        break

    REAL_SERVER = load_env("SERVER")
    MT_LOGIN = int(load_env("EXNESS_MT_LOGIN").strip())
    YOUR_SECRET = load_env("EXNESS_SECRET")

    train_loss = train_model(dataloader, model, criterion, optimizer, epochs=10)
    print("Train Loss:", train_loss)

    connect_real_account(MT_LOGIN, YOUR_SECRET, REAL_SERVER)

    import os 
    os.makedirs("Models", exist_ok=True)

    torch.save(model.state_dict(), 'Models/N-Beats.pth')
    
    import joblib
    joblib.dump(dataset.scaler, 'Models/nbeats_scaler.pkl')
    print("Saved model state and scaler.")

    print("Any NaN in df:", df.isna().any().any())
    print("Any Inf in df:", np.isinf(df.values).any())

    while True:
        # Get latest data
        new_df = get_latest_candles(symbol="BTCUSDT", interval="1m", limit=1000)
        new_df = pd.DataFrame(new_df, columns=['close', 'high', 'low', 'open', 'volume'])
        new_df_alpha = Alpha_Zero.colpute_all_alpha_factors(new_df)
        new_df_risk = Risk.colpute_all_risk_manager(df_sym=new_df)
        new_df_ind = alpha_factor.ta_factor_indcators(df=new_df)
     
        new_df = pd.concat([new_df, new_df_risk, new_df_ind, new_df_alpha], axis=1)
        new_df = new_df[FEATURES]

        new_df = new_df.replace([np.inf, -np.inf], np.nan)
        new_df = new_df.fillna(method='ffill').fillna(method='bfill')

        new_df = new_df.loc[:, ~new_df.columns.duplicated()]
        new_df = new_df.reindex(columns=FEATURES)
       
        new_df = new_df.sort_index(axis=1)        
        new_df = new_df.replace([np.inf, -np.inf], np.nan)
        new_df = new_df.ffill().bfill()

        if len(new_df) < seq_len:
                print(f"Not enough data to make a prediction. Required: {seq_len}, Available: {len(new_df)}")
                print("Done:::::::::::::::::::::::::::::::::::::::::::::::::::::")
                continue

        print("New_loader_datasets: ", new_df.head())
        print("Shape of datasets: ", new_df.shape)
        print("Any NaN in new_df:", new_df.isna().any().any())

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if new_df is not None:
            # Ensure all expected columns are present
            FEATURE_COLUMNS_TRAIN = FEATURES.copy()
            
            dup_df = new_df.columns[new_df.columns.duplicated()]
            print("duplicared: ", dup_df)

            new_df = new_df.loc[:, ~new_df.columns.duplicated()]
            print('shape of the new columns:', new_df.shape[0])

            new_df = new_df.reindex(columns=FEATURE_COLUMNS_TRAIN, fill_value=0)

            print("FEATURE_COLUMNS_TRAIN:", FEATURE_COLUMNS_TRAIN)
            print("New_df columns:", new_df.columns.tolist())

            sample_x, _ = next(iter(dataloader))
            input_size = sample_x.view(sample_x.size(0), -1).shape[1]
            
            prediction = predict_next(new_df,
                                      model,
                                      FEATURES,
                                      dataset.scaler,
                                      seq_len=seq_len
                                      )

            trend = "🔼 Up" if prediction > new_df["close"].iloc[-1]  else "🔽 Down" 

            print(f"[{datetime.now().strftime('%H:%M:%S')}] 🔮 close ≈ {prediction:.2f} USDT | Loss: {train_loss} | Trend: {trend}")
            
            actual_P = new_df["close"].iloc[-1]
            actual_price.append(actual_P)

            predicted_price.append(prediction)
            print(f"Actual Price: {actual_P:.2f} USDT")

            signal = generate_signal(prediction, actual_P, threshold=0.001)

            print(f"Signal: {signal}")

            execute_trade(symbol="BTCUSDm",  
                          signal=signal,
                          lot=0.01
                          )
            
            time.sleep(60)  

