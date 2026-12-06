import pandas as pd

def main():
    df = pd.read_csv("data/H2.csv")
    print("shape:", df.shape)
    print("\ndtypes:\n", df.dtypes)
    print("\nmissing:\n", df.isna().sum())

if __name__ == "__main__":
    main()