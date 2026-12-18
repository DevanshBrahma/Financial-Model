"""Default settings for the pipeline.

Keeping the numbers in one place means the CLI, the README, and the tests
all refer to the same values.
"""

DEFAULT_TICKER = "AAPL"
# Large US stocks across sectors, used for the multi-ticker comparison
DEFAULT_TICKERS = (
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",  # technology
    "JPM", "BAC",                              # banks
    "XOM", "CVX",                              # energy
    "JNJ", "KO", "PG", "WMT",                  # health, staples, retail
)
DEFAULT_START = "2018-01-01"
DEFAULT_END = "2024-12-31"

SEQ_LENGTH = 60          # days of history the LSTM sees per prediction
TRAIN_RATIO = 0.8        # chronological split: first 80% train, last 20% test
EPOCHS = 25
BATCH_SIZE = 32
LSTM_UNITS = 50
DROPOUT = 0.2
EARLY_STOPPING_PATIENCE = 5
VALIDATION_SPLIT = 0.1   # last 10% of the training split, chronologically

COST_BPS = 5.0          # proportional cost per unit of position change
SEEDS = (42, 43, 44)    # TensorFlow is not fully deterministic, so repeat runs
BASELINE_MA_WINDOW = 20  # moving-average baseline window (days)
