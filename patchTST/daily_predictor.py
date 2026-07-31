import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import yfinance as yf

# Hyperparameters
LOOKBACK = 10        # Number of historical days used as context
PATCH_LEN = 4        # Sub-series patch length
STRIDE = 2           # Patch overlap step size
NUM_CHANNELS = 5     # Close_Ret, Open_Ret, High_Ret, Low_Ret, Vol_Log
D_MODEL = 32         # Latent representation dimension

CSV_PATH = "/kaggle/working/reliance.csv"
MODEL_WEIGHTS_FILE = "/kaggle/working/patchtst_weights.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class PatchTSTClassifier(nn.Module):
    def __init__(self, num_channels=5, lookback=10, patch_len=4, stride=2, d_model=32, nhead=2, num_layers=1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (lookback - patch_len) // stride + 1
        
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=64, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_channels * self.num_patches * d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        B, L, M = x.shape
        channel_encodings = []
        for m in range(M):
            c_x = x[:, :, m]
            patches = c_x.unfold(dimension=1, size=self.patch_len, step=self.stride)
            out = self.patch_embed(patches) + self.pos_embed
            out = self.transformer(out)
            channel_encodings.append(out)
            
        concat_out = torch.stack(channel_encodings, dim=1)
        return self.head(concat_out).squeeze(-1)


def fetch_and_preprocess():
    """Downloads updated yfinance data, computes returns, and normalizes features."""
    ticker = "RELIANCE.NS"
    df_raw = yf.download(ticker, start="2010-01-01", end=None)

    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)

    df_raw = df_raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    df_raw.to_csv(CSV_PATH)

    df = df_raw.copy()
    
    # Feature engineering: 1-day log returns
    df['Close_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Open_Ret']  = np.log(df['Open'] / df['Close'].shift(1))
    df['High_Ret']  = np.log(df['High'] / df['Close'].shift(1))
    df['Low_Ret']   = np.log(df['Low'] / df['Close'].shift(1))
    df['Vol_Log']   = np.log1p(df['Volume'])

    df = df.dropna()
    feature_cols = ['Close_Ret', 'Open_Ret', 'High_Ret', 'Low_Ret', 'Vol_Log']
    
    # Standardize features using complete history as context
    mean = df[feature_cols].mean()
    std = df[feature_cols].std().replace(0, 1e-6)
    
    norm_data = (df[feature_cols] - mean) / std
    return df, norm_data, feature_cols


def predict_next_day_signal(epochs=20, batch_size=32, lr=1e-4):
    df, norm_data, feature_cols = fetch_and_preprocess()

    # ----------------------------------------------------
    # 1. PREPARE DATASET USING NORMALIZED FEATURES
    # ----------------------------------------------------
    class OHLCVDataset(torch.utils.data.Dataset):
        def __init__(self, norm_df, raw_df, lookback=10):
            # FIX 1: Pass normalized features instead of raw df
            self.data = norm_df[feature_cols].values
            self.close_ret = raw_df['Close_Ret'].values
            self.lookback = lookback

        def __len__(self):
            return len(self.data) - self.lookback

        def __getitem__(self, idx):
            x = self.data[idx : idx + self.lookback]
            # Target is whether the close return AFTER the lookback window is positive
            next_day_ret = self.close_ret[idx + self.lookback]
            y = 1.0 if next_day_ret > 0 else 0.0
            return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    dataset = OHLCVDataset(norm_data, df, lookback=LOOKBACK)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ----------------------------------------------------
    # 2. INITIALIZE MODEL & WEIGHTS
    # ----------------------------------------------------
    model = PatchTSTClassifier(
        num_channels=NUM_CHANNELS, lookback=LOOKBACK, patch_len=PATCH_LEN, stride=STRIDE, d_model=D_MODEL
    ).to(device)

    if os.path.exists(MODEL_WEIGHTS_FILE):
        model.load_state_dict(torch.load(MODEL_WEIGHTS_FILE, map_location=device))
        print("[✓] Pre-trained weights loaded successfully.")
    else:
        print("[!] No weights found. Training from scratch...")

    # ----------------------------------------------------
    # 3. TRAINING LOOP
    # ----------------------------------------------------
    criterion = nn.BCEWithLogitsLoss()
    # FIX 2: Lower LR (1e-4) to prevent loss getting stuck at 0.6931
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    model.train()
    print(f"[*] Training for {epochs} epochs on {len(dataset)} samples...")

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x_batch, y_batch in dataloader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            
            # Gradient clipping to prevent exploding/vanishing gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(y_batch)

        avg_loss = total_loss / len(dataset)
        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), MODEL_WEIGHTS_FILE)
    print(f"[✓] Weights saved to {MODEL_WEIGHTS_FILE}.")

    # ----------------------------------------------------
    # 4. PREDICTION FOR TOMORROW
    # ----------------------------------------------------
    model.eval()

    # Extract last LOOKBACK days from normalized data
    x_context = norm_data.iloc[-LOOKBACK:].values
    x_context_tensor = torch.tensor([x_context], dtype=torch.float32).to(device)

    with torch.no_grad():
        logit = model(x_context_tensor)
        prob = torch.sigmoid(logit).item()

    signal = "BUY" if prob > 0.5 else "SELL"
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    latest_close = df['Close'].iloc[-1]

    print("\n" + "="*50)
    print(f" LATEST DATA DATE : {latest_date}")
    print(f" LATEST CLOSE     : ₹{latest_close:.2f}")
    print(f" PROBABILITY UP   : {prob * 100:.2f}%")
    print(f" SIGNAL FOR NEXT TRADING DAY: >>> {signal} <<<")
    print("="*50 + "\n")


# Execute
predict_next_day_signal(epochs=30, lr=1e-3)
