import ccxt
import pandas as pd
from datetime import datetime, timedelta
import time
import os


exchange = ccxt.binance()
symbol = 'BTC/USDT'
limit = 1000
path = 'dataset/BITCOIN.csv'

# RUN the update
def update():    #
    if os.path.exists(path):
       existing_df = pd.read_csv(path, parse_dates=['timestamp'])
       if not existing_df.empty:
           last_timestamp = existing_df['timestamp'].max()
           since = int((last_timestamp + timedelta(minutes=1)).timestamp() * 1000)
       else:
           since = exchange.parse8601('2026-01-08 21:07:00')
    else:
       since = exchange.parse8601('2026-01-08 21:07:00')

    file_exists = os.path.exists(path)

    while since < exchange.milliseconds():
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe='1m', since=since, limit=limit)
        if not ohlcv:
            break

        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

        df.to_csv(path, mode='a', header=not file_exists, index=False)
        file_exists = True

        since = ohlcv[-1][0] + 60_000  
        time.sleep(0.5)
