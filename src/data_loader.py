import json
import pandas as pd

def load_twibot(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_cresci(path):
    return pd.read_csv(path)