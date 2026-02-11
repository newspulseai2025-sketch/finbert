import yfinance as yf
import pandas as pd

# === BTC/USD ===
btc = yf.Ticker("BTC-USD")
btc_hist = btc.history(period="1y", interval="1h")  # last 1 year, 1-hour bars
btc_hist.reset_index(inplace=True)  # make 'Datetime' a column
btc_hist.to_csv("data/btc_prices.csv", index=False)
print("Saved BTC price history:", btc_hist.shape)

# === XAU/USD ===
xau = yf.Ticker("GC=F")  # Gold futures (XAU/USD)
xau_hist = xau.history(period="1y", interval="1h")
xau_hist.reset_index(inplace=True)
xau_hist.to_csv("data/xau_prices.csv", index=False)
print("Saved XAU price history:", xau_hist.shape)
