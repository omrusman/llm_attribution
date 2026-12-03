import pandas as pd
from pathlib import Path

base_dir = Path(".")
raw_dir = base_dir / "raw"
cleaned_dir = base_dir / "cleaned"

cleaned_dir.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(raw_dir / "oliveiraTrain.csv")
test = pd.read_csv(raw_dir / "oliveiraTest.csv")

required_columns = {"Sample", "Author"}

if not required_columns.issubset(train.columns):
    raise ValueError("Training dataset is missing required columns.")

if not required_columns.issubset(test.columns):
    raise ValueError("Test dataset is missing required columns.")

overlapping_samples = set(train["Sample"])

clean_test = test[
    ~test["Sample"].isin(overlapping_samples)
].copy()

validation = train.groupby("Author", group_keys=False).sample(
    n=1,
    random_state=42
)

clean_train = train.drop(validation.index)

clean_train.to_csv(cleaned_dir / "oliveiraTrain.csv", index=False)
clean_test.to_csv(cleaned_dir / "oliveiraTest.csv", index=False)
validation.to_csv(cleaned_dir / "oliveiraVal.csv", index=False)

print("Original training articles:", len(train))
print("Original test articles:", len(test))
print("Overlapping articles removed:", len(test) - len(clean_test))

print("\nFinal datasets:")
print("Training:", len(clean_train))
print("Validation:", len(validation))
print("Testing:", len(clean_test))

print("\nUnique authors:")
print("Training:", clean_train["Author"].nunique())
print("Validation:", validation["Author"].nunique())
print("Testing:", clean_test["Author"].nunique())

print("\nDatasets saved successfully in:", cleaned_dir)