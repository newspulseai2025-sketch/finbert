import feedparser
import pandas as pd
from datetime import datetime

RSS_FEEDS = {
    "crypto": "https://www.investing.com/rss/news_301.rss"
}

def fetch_news():
    all_news = []

    for market, url in RSS_FEEDS.items():
        feed = feedparser.parse(url)

        for entry in feed.entries:
            all_news.append({
                "timestamp": entry.get("published", ""),
                "headline": entry.get("title", ""),
                "source": "investing.com",
                "market_hint": market
            })

    return pd.DataFrame(all_news)

if __name__ == "__main__":
    df = fetch_news()
    df["ingested_at"] = datetime.utcnow()
    df.to_csv("data/btc_news.csv", index=False)