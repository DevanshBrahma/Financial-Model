import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from .config import (
        BATCH_SIZE,
        DROPOUT,
        EARLY_STOPPING_PATIENCE,
        EPOCHS,
        LSTM_UNITS,
        SEQ_LENGTH,
        TRAIN_RATIO,
        VALIDATION_SPLIT,
    )
    from .indicators import FEATURE_COLS
except ImportError:
    from config import (
        BATCH_SIZE,
        DROPOUT,
        EARLY_STOPPING_PATIENCE,
        EPOCHS,
        LSTM_UNITS,
        SEQ_LENGTH,
        TRAIN_RATIO,
        VALIDATION_SPLIT,
    )
    from indicators import FEATURE_COLS


def create_sequences(features: np.ndarray, target: np.ndarray, seq_length: int = SEQ_LENGTH):
    """Pair each window of `seq_length` past rows with the target on the next row.

    Row i of `target` is the return from day i-1 to day i. The window
    features[i-seq_length : i] ends on day i-1, so the input only uses
    information available before the day being predicted.
    """
    X, y = [], []
    for i in range(seq_length, len(features)):
        X.append(features[i - seq_length : i])
        y.append(target[i])
    return np.array(X), np.array(y)


def prepare_train_test_data(
    df,
    feature_cols=None,
    seq_length: int = SEQ_LENGTH,
    train_ratio: float = TRAIN_RATIO,
    split_idx: int = None,
    test_end: int = None,
):
    """Build train and test sequences.

    By default the split is `train_ratio` of the rows. `split_idx` overrides it,
    and `test_end` ends the test window early (used by walk-forward testing).
    Scalers are fit on rows before `split_idx` only.
    """
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    if "Log_Return" not in df.columns:
        raise ValueError("DataFrame must contain a 'Log_Return' column (run add_indicators first).")
    if not feature_cols:
        raise ValueError("No valid feature columns found in DataFrame.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}.")

    if split_idx is None:
        split_idx = int(len(df) * train_ratio)
    if test_end is None:
        test_end = len(df)
    if split_idx <= seq_length:
        raise ValueError(
            f"Not enough training rows ({split_idx}) for seq_length={seq_length}. "
            "Expand the date range or reduce seq_length."
        )
    if split_idx >= test_end or test_end > len(df):
        raise ValueError("Not enough rows left for the out-of-sample test split.")

    raw_features = df[feature_cols].values.astype(np.float64)
    raw_target = df[["Log_Return"]].values.astype(np.float64)

    # Fit scalers strictly on the training split to prevent data leakage.
    # Returns are centred near zero, so standardising suits them better than min-max.
    feature_scaler = MinMaxScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(raw_features[:split_idx])
    target_scaler.fit(raw_target[:split_idx])

    scaled_features = feature_scaler.transform(raw_features)
    scaled_target = target_scaler.transform(raw_target)

    X_all, y_all = create_sequences(scaled_features, scaled_target, seq_length)
    train_end = split_idx - seq_length
    test_stop = test_end - seq_length  # sequence index for the last test row, exclusive

    X_train, y_train = X_all[:train_end], y_all[:train_end]
    X_test, y_test = X_all[train_end:test_stop], y_all[train_end:test_stop]

    return X_train, y_train, X_test, y_test, target_scaler, split_idx


def train_lstm_and_predict(
    df,
    feature_cols=None,
    seq_length: int = SEQ_LENGTH,
    train_ratio: float = TRAIN_RATIO,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
    split_idx: int = None,
    test_end: int = None,
):
    """Train on the training split and predict next-day log returns out of sample.

    Returns the out-of-sample rows with three extra columns:
    - Prev_Close: the previous day's close (the base for each forecast)
    - Predicted_Return: the forecast next-day log return
    - Predicted_Close: Prev_Close * exp(Predicted_Return), the implied price
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    # Seed Python, NumPy, and TensorFlow together, and ask TensorFlow for deterministic
    # kernels. Without this, identical runs can differ noticeably on CPU.
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    X_train, y_train, X_test, _, target_scaler, split_idx = prepare_train_test_data(
        df,
        feature_cols=feature_cols,
        seq_length=seq_length,
        train_ratio=train_ratio,
        split_idx=split_idx,
        test_end=test_end,
    )
    if test_end is None:
        test_end = len(df)

    n_features = X_train.shape[2]
    model = Sequential(
        [
            Input(shape=(seq_length, n_features)),
            LSTM(LSTM_UNITS, return_sequences=True),
            Dropout(DROPOUT),
            LSTM(LSTM_UNITS),
            Dropout(DROPOUT),
            Dense(1),
        ]
    )

    model.compile(optimizer="adam", loss="mse")

    callbacks = []
    fit_kwargs = {"epochs": epochs, "batch_size": batch_size, "verbose": 0}
    if len(X_train) >= 20:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
            )
        )
        fit_kwargs["validation_split"] = VALIDATION_SPLIT
        fit_kwargs["callbacks"] = callbacks

    model.fit(X_train, y_train, **fit_kwargs)

    preds = model.predict(X_test, verbose=0)
    preds = target_scaler.inverse_transform(preds).ravel()

    out = df.iloc[split_idx:test_end].copy()
    out["Prev_Close"] = df["Close"].shift(1).iloc[split_idx:test_end]
    out["Predicted_Return"] = preds
    out["Predicted_Close"] = out["Prev_Close"] * np.exp(preds)

    return out, preds
