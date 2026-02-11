import pandas as pd

XAU_KEYWORDS = ["gold", "xau", "bullion", "fed", "inflation", "interest rates", "cpi", "safe haven"]
BTC_KEYWORDS = ["bitcoin", "btc", "crypto", "blockchain", "etf", "sec", "mining", "halving"]

MACRO_KEYWORDS = ["fed", "inflation", "cpi", "interest rates", "gdp", "employment"]
REGULATION_KEYWORDS = ["sec", "ban", "approval", "etf", "regulation", "lawsuit"]
INSTITUTIONAL_KEYWORDS = ["blackrock", "goldman", "bank", "investment"]

def add_features(text):
    text = text.lower()
    features = {
        "xau_flag": int(any(k in text for k in XAU_KEYWORDS)),
        "btc_flag": int(any(k in text for k in BTC_KEYWORDS)),
        "macro_flag": int(any(k in text for k in MACRO_KEYWORDS)),
        "regulation_flag": int(any(k in text for k in REGULATION_KEYWORDS)),
        "institutional_flag": int(any(k in text for k in INSTITUTIONAL_KEYWORDS))
    }
    return features

if __name__ == "__main__":
    df = pd.read_csv("data/clean_gold.csv")
    features_df = df["clean_text"].apply(add_features).apply(pd.Series)
    df = pd.concat([df, features_df], axis=1)
    df.to_csv("data/features_gold.csv", index=False)