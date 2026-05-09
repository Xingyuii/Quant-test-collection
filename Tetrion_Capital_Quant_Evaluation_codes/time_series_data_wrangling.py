import pandas as pd

def generate_price_lag(price_df: pd.DataFrame) -> list[int]:
    # ensure sorted
    df = price_df.sort_values("datetime").reset_index(drop=True)

    # lookup times: each row's time + 5s
    left = df[["datetime"]].copy()
    left["datetime"] = left["datetime"] + pd.Timedelta(seconds=5)

    # first known price at or after (time + 5s)
    lag = pd.merge_asof(left, df, on="datetime", direction="forward")["price"]

    # drop rows that have no future price (tail) and return ints
    return lag.dropna().astype(int).tolist()

# test
data = {
    "datetime": [
        "2021-03-02 08:45:00.225230932",
        "2021-03-02 08:45:00.521249056",
        "2021-03-02 08:45:00.707079887",
        "2021-03-02 08:45:06.812038898",
        "2021-03-02 08:45:22.634416103",
        "2021-03-02 08:46:00.099961042",
        "2021-03-02 08:46:32.700498104",
        "2021-03-02 08:46:32.700498104",
        "2021-03-02 08:47:42.599850893",
        "2021-03-02 08:47:50.107297897"
    ],
    "price": [100,101,102,103,104,105,106,107,108,109]
}
df = pd.DataFrame(data)
df["datetime"] = pd.to_datetime(df["datetime"])

print(generate_price_lag(df))
