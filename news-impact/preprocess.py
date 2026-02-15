import pandas as pd
import re
import html

def clean_text(text):
    text = str(text).lower()
    text = html.unescape(text)            # convert HTML entities
    text = re.sub(r"http\S+", "", text)   # remove URLs
    text = re.sub(r"<.*?>", "", text)     # remove HTML tags
    text = re.sub(r"[^a-z0-9\s\.\-]", "", text)  # keep letters, numbers, dot, dash
    text = re.sub(r"\s+", " ", text)      # remove extra spaces
    return text.strip()

if __name__ == "__main__":
    df = pd.read_csv("data/btc_news_0215.csv")
    df["clean_text"] = (df["title"].fillna("")).apply(clean_text)
    df.to_csv("data/clean_btc_0215.csv", index=False)