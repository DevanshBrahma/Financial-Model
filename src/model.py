import numpy as np
from sklearn.preprocessing import MinMaxScaler

try:
    from .indicators import FEATURE_COLS
except ImportError:
    from indicators import FEATURE_COLS


def create_sequences(features: np.ndarray, target: np.ndarray, seq_length: int = 60):
    X, y = [], []
    for i in range(seq_length, len(features)):
        X.append(features[i - seq_length : i])
        y.append(target[i])
    return np.array(X), np.array(y)


def prepare_train_test_data(
    df,
    feature_cols=None,
    seq_length: int = 60,
    train_ratio: float = 0.8,
):
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain a 'Close' column.")
    if not feature_cols:
        raise ValueError("No valid feature columns found in DataFrame.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}.")

    split_idx = int(len(df) * train_ratio)
    if split_idx <= seq_length:
        raise ValueError(
            f"Not enough training rows ({split_idx}) for seq_length={seq_length}. "
            "Expand the date range or reduce seq_length."
        )
    if split_idx >= len(df):
        raise ValueError("Not enough rows left for the out-of-sample test split.")

    raw_features = df[feature_cols].values.astype(np.float64)
    raw_target = df[["Close"]].values.astype(np.float64)

    # Fit scalers strictly on the training split to prevent data leakage
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(raw_features[:split_idx])
    target_scaler.fit(raw_target[:split_idx])

    scaled_features = feature_scaler.transform(raw_features)
    scaled_target = target_scaler.transform(raw_target)

    X_all, y_all = create_sequences(scaled_features, scaled_target, seq_length)
    train_end = split_idx - seq_length

    X_train, y_train = X_all[:train_end], y_all[:train_end]
    X_test, y_test = X_all[train_end:], y_all[train_end:]

    return X_train, y_train, X_test, y_test, target_scaler, split_idx


def train_lstm_and_predict(
    df,
    feature_cols=None,
    seq_length: int = 60,
    train_ratio: float = 0.8,
    epochs: int = 25,
    batch_size: int = 32,
    seed: int = 42,
):
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    np.random.seed(seed)
    tf.random.set_seed(seed)

    X_train, y_train, X_test, _, target_scaler, split_idx = prepare_train_test_data(
        df,
        feature_cols=feature_cols,
        seq_length=seq_length,
        train_ratio=train_ratio,
    )

    n_features = X_train.shape[2]
    model = Sequential(
        [
            Input(shape=(seq_length, n_features)),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(1),
        ]
    )

    model.compile(optimizer="adam", loss="mse")

    callbacks = []
    fit_kwargs = {"epochs": epochs, "batch_size": batch_size, "verbose": 0}
    if len(X_train) >= 20:
        callbacks.append(
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        )
        fit_kwargs["validation_split"] = 0.1
        fit_kwargs["callbacks"] = callbacks

    model.fit(X_train, y_train, **fit_kwargs)

    preds = model.predict(X_test, verbose=0)
    preds = target_scaler.inverse_transform(preds).ravel()

    out = df.iloc[split_idx:].copy()
    out["Prev_Close"] = df["Close"].shift(1).iloc[split_idx:]
    out["Predicted_Close"] = preds

    return out, preds

