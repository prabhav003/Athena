import pandas as pd


class FeatureBuilder:

    def transform(self, df):

        data = df.copy()

        # Daily Return
        data["Return"] = data["Close"].pct_change()

        # EMA 10
        data["EMA10"] = data["Close"].ewm(span=10, adjust=False).mean()

        # EMA 20
        data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()

        # RSI 14
        delta = data["Close"].diff()

        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)

        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()

        rs = avg_gain / avg_loss
        data["RSI14"] = 100 - (100 / (1 + rs))

        # MACD
        ema12 = data["Close"].ewm(span=12, adjust=False).mean()
        ema26 = data["Close"].ewm(span=26, adjust=False).mean()

        data["MACD"] = ema12 - ema26

        # ATR 14
        high_low = data["High"] - data["Low"]
        high_close = (data["High"] - data["Close"].shift()).abs()
        low_close = (data["Low"] - data["Close"].shift()).abs()

        true_range = pd.concat(
            [high_low, high_close, low_close],
            axis=1
        ).max(axis=1)

        data["ATR14"] = true_range.rolling(window=14).mean()

        # Volume Ratio
        volume_mean = data["Volume"].rolling(window=20).mean()
        data["VolumeRatio"] = data["Volume"] / volume_mean


        return data