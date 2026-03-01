import pandas as pd 
import numpy as np 
import os

import torch
from torch.utils.data import DataLoader

import logs
from dotenv import load_dotenv
from core.risk_model import Risk
from core.exness import conected_with_real_main_account
from core.updata_dataset import update
from core.model import (NBeatsBlock,
                        NBeats,
                        TrendBasis,
                        GenericBasis,
                        SeasonalityBasis,
                        genlenDataset)

load_dotenv()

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
            x_train, y_train = x_train.to(device), y_train.to(device)
            optimizer.zero_grad()
            output = model(x_train)
            loss = criterion(output, y_train)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    return total_loss / len(dataloader)        


def predict_next(new_df, model, FEATURE_COLUMNS, seq_len=10):
    model.eval()
    data = torch.tensor(new_df[FEATURE_COLUMNS].values[-seq_len:], dtype=torch.float32).flatten().unsqueeze(0)
    print("Model input_size:", model.input_size)
    print("Actual input:", data.shape[1])
    with torch.no_grad():
        prediction = model(data)
    return prediction.item()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
criterion = torch.nn.MSELoss()
IR = 1e-3

if __name__ == "__main__":
    update()
    logs

    df = pd.read_csv('dataset\BITCOIN.csv').head(10000)
    
    df = pd.DataFrame(df, columns=['close', 'high', 'low', 'open', 'volume'])

    FEATURE_COLUMNS = df.columns.tolist()
    qen_len = 20  # input window length (time steps)

    dataset = genlenDataset(df, FEATURE_COLUMNS, qel_len=qen_len)

    batch_size = 8
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    num_features = len(FEATURE_COLUMNS)
    input_size = num_features * qen_len
    forecast_size = 1
    backcast_size = input_size - forecast_size

    blocks = torch.nn.ModuleList()
    for _ in range(3):  # Create 3 blocks
        theta = forecast_size + num_features
        blocks.append(NBeatsBlock(input_size=input_size, theta_size=theta, basis_function=GenericBasis(backcast_size=backcast_size,forecast_size=forecast_size)))

    model = NBeats(blocks=blocks, input_size=input_size, forecast_size=forecast_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=IR)

    YOUR_API_KEY = load_env("EXNESS_API_KEY")
    YOUR_SECRET = load_env("EXNESS_SECRET")

    print("YOUR_API_KEY:", YOUR_API_KEY)
    print("YOUR_SECRET:", YOUR_SECRET)

    train_loss = train_model(dataloader, model, criterion, optimizer, epochs=10)
    print("Train Loss:", train_loss)

    conected_with_real_main_account(YOUR_API_KEY, YOUR_SECRET)



