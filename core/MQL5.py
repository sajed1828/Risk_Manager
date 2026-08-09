import MetaTrader5 as mt5


def generate_signal(prediction, last_price, threshold=0.001):
    if prediction > last_price * (1 + threshold):
        return "BUY"
    elif prediction < last_price * (1 - threshold):
        return "SELL"
    else:
        return "HOLD"

def close_trade(position):
    symbol = position.symbol
    volume = position.volume
    ticket = position.ticket

    if position.type == 0:  # BUY
        order_type = mt5.ORDER_TYPE_SELL
        price = mt5.symbol_info_tick(symbol).bid
    else:  # SELL
        order_type = mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(symbol).ask

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 10,
        "magic": 123456,
        "comment": "Close trade",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    print("Close result:", result)


def execute_trade(symbol, signal, lot:int):
    if signal == "HOLD":
        print("No Trade")
        return

    price = mt5.symbol_info_tick(symbol).ask if signal == "BUY" else mt5.symbol_info_tick(symbol).bid

    order_type = mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL
    # Print account info
    account_info = mt5.account_info()
    if account_info:
      print("Account Balance:", account_info.balance)
      print("Account Equity:", account_info.equity)
      print("Account Leverage:", account_info.leverage)
    else:
      print("Failed to get account info")

    # Make sure symbol is available in Market Watch
    if not mt5.symbol_select(symbol, True):
      print(f"Failed to select symbol {symbol}")
      mt5.shutdown()
      exit()
    symbol_info = mt5.symbol_info(symbol)
    point = symbol_info.point
    stop_level = symbol_info.trade_stops_level * point
    
    min_distance = max(50, stop_level + (10 * point))  

    if signal == "BUY":
        sl = price - min_distance
        tp = price + (min_distance * 2)
    
    elif signal == "SELL":
        sl = price + min_distance
        tp = price - (min_distance * 2)    
    
    print("Stop level:", stop_level)  
    if sl * point < stop_level:
            print(f"SL is too close to the current price. Minimum SL distance: {stop_level/point} points")
            return

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": 123456,
        "comment": "AI trade",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    positions = mt5.positions_get(symbol="BTCUSDm")

    if positions:
      for pos in positions:
        if signal == "BUY" and pos.type == 1:
            close_trade(pos)
        elif signal == "SELL" and pos.type == 0:
            close_trade(pos)

    result = mt5.order_send(request)
    print("Trade result:", result)

def has_open_position(symbol):
    positions = mt5.positions_get(symbol=symbol)
    return positions is not None and len(positions) > 0

def connect_real_account(ACCOUNT_NUMBER, PASSWORD, SERVER):
   # conncet with MQL5 (Real/Demo) account and execute a trade
 
   if not mt5.initialize(login=ACCOUNT_NUMBER, password=PASSWORD, server=SERVER):
      print("Failed to connect to MT5")
      print(mt5.last_error())
      mt5.shutdown()
      exit()
   else:
      print("MT5 connected successfully")


