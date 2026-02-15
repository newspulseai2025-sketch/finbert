import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

MODEL_NAME = "ProsusAI/finbert"
INPUT_FILE = "data/clean_btc_0215.csv"
OUTPUT_FILE = "data/impact_btc_0215.csv"
AGG_OUTPUT_FILE = "data/impact_btc_0215_hourly.csv"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

def finbert_score(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits.numpy()[0]
    probs = softmax(logits)

    p_negative, p_neutral, p_positive = probs
    raw_score = p_positive - p_negative  # [-1, +1]

    return raw_score, p_positive, p_negative, p_neutral


def impact_score(row):
    score = row["raw_score"]

    if row["market_hint"] == "gold":
        score += 0.15 * row["macro_flag"]
        score += 0.10 * row["institutional_flag"]

    elif row["market_hint"] == "crypto":
        score += 0.20 * row["regulation_flag"]
        score += 0.15 * row["institutional_flag"]

    return np.tanh(score)



def main():
    df = pd.read_csv(INPUT_FILE)

    df["datetime"] = pd.to_datetime(df["datetime"])

    scores = df["clean_text"].apply(finbert_score)

    df["raw_score"] = scores.apply(lambda x: x[0])
    df["p_positive"] = scores.apply(lambda x: x[1])
    df["p_negative"] = scores.apply(lambda x: x[2])
    df["p_neutral"] = scores.apply(lambda x: x[3])


    df.to_csv(OUTPUT_FILE, index=False)

    hourly = (
        df.groupby(pd.Grouper(key="datetime", freq="1H"))
        .agg(
            signal_score=("raw_score", "mean"),
            news_count=("raw_score", "count"),
            signal_std=("raw_score", "std"),
            max_score=("raw_score", "max"),
            min_score=("raw_score", "min")
        )
        .reset_index()
    )

    hourly.to_csv(AGG_OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()