import ccxt

def conected_with_real_main_account(YOUR_API_KEY: str, YOUR_SECRET: str):

   exchange = ccxt.exness({
    'apiKey': YOUR_API_KEY,
    'secret': YOUR_SECRET,
    })

   ticker = exchange.fetch_ticker('BTC/USD')
   print(ticker['last'])
   
   order = exchange.create_market_buy_order('BTC/USD', 0.01)
