import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

MODEL_NAME = "ProsusAI/finbert"
INPUT_FILE = "data/features_gold.csv"
OUTPUT_FILE = "data/impact_gold.csv"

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


    scores = df["clean_text"].apply(finbert_score)

    df["raw_score"] = scores.apply(lambda x: x[0])
    df["p_positive"] = scores.apply(lambda x: x[1])
    df["p_negative"] = scores.apply(lambda x: x[2])
    df["p_neutral"] = scores.apply(lambda x: x[3])


    df["impact_score"] = df.apply(impact_score, axis=1)


    df.to_csv(OUTPUT_FILE, index=False)



if __name__ == "__main__":
    main()