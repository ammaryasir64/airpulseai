# AirPulse AI: 24-hour AQI forecasting with PyTorch and MLflow

Forecasts AQI 1 to 24 hours ahead for Faisalabad, Islamabad, Karachi, Lahore, Multan, Peshawar, Quetta and Rawalpindi.

## Data
Hourly OpenWeather air pollution values stored in Supabase (read only), 30 October to 26 December 2026.
AQI is the higher of the PM2.5 and PM10 sub-indices (EPA breakpoints), an approximation from modelled data.
Rows for hours later than their fetch time were forecasts and are removed. Times are Pakistan time.

## Model
- Inputs (24): PM2.5, PM10 and AQI at T, T-1, T-2, T-24; city one-hot; hour and weekday as sine and cosine.
- Outputs (24): AQI at T+1 to T+24, predicted directly.
- MLP: 24 -> 128 (ReLU) -> 64 (ReLU) -> 24, MSE loss, Adam. Seed 42.
- The selected run learns the change from the current AQI.

## Split (chronological, 24-hour gaps)
| Split | Forecast origins | Samples |
|---|---|---|
| Train | 31 Oct - 5 Dec | 6224 |
| Validation | 8 - 14 Dec | 1344 |
| Test | 17 - 25 Dec | 1656 |

Scaling is fitted on the training data only.

## Tuning
12 manual runs: learning rate 0.0003 / 0.001 / 0.003, batch 32 / 64 / 256, layers 64-32 / 128-64 / 256-128,
dropout 0 / 0.2, weight decay 0 / 0.001, delta target on / off; up to 60 epochs with early stopping (patience 10).
Runs were compared on validation MAE only. Best: `10-delta` (21.67; persistence 26.08).

## Test results
| | MAE | RMSE | R² |
|---|---|---|---|
| MLP | 28.40 | 44.01 | 0.740 |
| Persistence | 33.67 | 49.30 | 0.673 |

| Hours ahead | 1 | 6 | 12 | 24 |
|---|---|---|---|---|
| MLP MAE | 6.13 | 22.64 | 30.96 | 38.50 |
| Persistence MAE | 6.42 | 30.73 | 40.38 | 36.75 |

The model is worse than persistence at 24 hours ahead. In the best run, validation loss was lowest at epoch 7
while training loss kept falling afterwards (overfitting), so early stopping keeps the epoch 7 weights.

## Run (PowerShell, Python 3.13)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-train.txt
# .env: SUPABASE_URL=...  and  SUPABASE_KEY=<publishable key>
python -m pytest -q
python -m src.model      # one training batch and tensor shapes
python -m src.tune       # trains all runs and registers the best model
python -m src.evaluate   # scores the test set once
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m src.predict Lahore --mlflow
streamlit run app.py
```
The dashboard loads `artifacts/model.pt` and never trains. The MLflow database stays on the training laptop;
the dashboard shows an exported summary.

## Limits
Less than two months of winter data, one week of validation, one seed, no weather features.
