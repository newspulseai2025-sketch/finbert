import requests
import pandas as pd

API_KEY = "d68trihr01qs7u9k0bqgd68trihr01qs7u9k0br0"

url = f"https://finnhub.io/api/v1/news?category=crypto&token={API_KEY}"

news = requests.get(url).json()

rows = []

for item in news:
    rows.append({
        "timestamp": item["datetime"],
        "title": item["headline"],
        "source": item["source"],
        "url": item["url"]
    })

df = pd.DataFrame(rows)
df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")

df.to_csv("data/btc_news_0215.csv", index=False)