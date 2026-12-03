import pandas as pd

topic_map = {
    0: "Politics",
    1: "Technology",
    2: "Tourism",
    3: "Literature",
    4: "Gastronomy",
    5: "Health",
    6: "Sports",
    7: "Law",
    8: "Miscellaneous",
    9: "Economics",
}

files = [
    "cleaned/oliveiraTrain.csv",
    "cleaned/oliveiraVal.csv",
    "cleaned/oliveiraTest.csv",
]

for path in files:
    df = pd.read_csv(path)
    df["topic_label"] = df["topic_id"].map(topic_map)
    df.to_csv(path, index=False)