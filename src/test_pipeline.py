"""
test_pipeline.py
================
Quick automatic self-test (takes ~30 seconds). Run:
    python src/test_pipeline.py
It checks the data pipeline, the metrics (against scikit-learn), the models and one tiny training run.
"""
import config  # noqa: F401

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error

import data_utils
import metrics
import models
import train


def main():
    # 1. data + leakage checks
    df, rep = data_utils.clean_series(data_utils.load_stock("AAPL"))
    assert rep["missing_after"] == 0
    for scaling in ("relative", "minmax"):
        d = data_utils.prepare_from_dataframe(df, window=30, scaling=scaling)
        checks = data_utils.check_no_leakage(d, df.Close.values)
        assert all(checks.values()), checks
        assert d.X["train"].shape[1:] == (30, 1)
        # scaled -> unscaled must give back the real prices
        back = d.inverse_target(d.y["test"], "test")
        assert np.allclose(back, d.y_price["test"], rtol=1e-4), "inverse scaling is wrong"
    print("[OK] data preparation, leakage checks and inverse scaling")

    # 2. metrics against scikit-learn
    y = np.array([10.0, 11.0, 12.5, 13.0]); p = np.array([10.5, 10.0, 12.0, 14.0])
    assert np.isclose(metrics.mae(y, p), mean_absolute_error(y, p))
    assert np.isclose(metrics.mse(y, p), mean_squared_error(y, p))
    assert np.isclose(metrics.mape(y, p), mean_absolute_percentage_error(y, p) * 100)
    print("[OK] MAE / MSE / MAPE agree with scikit-learn")

    # 3. models build and give the right output shape
    for mt in config.MODEL_TYPES:
        m = models.build_model(mt, 30)
        assert m.output_shape == (None, 1)
    print("[OK] MLP, RNN, LSTM and GRU build correctly")

    # 4. one tiny training run
    d = data_utils.prepare_from_dataframe(df, window=30)
    model, hist, _ = train.train_model("GRU", d, epochs=2)
    res = train.evaluate_prices(d, train.predict_prices(model, d))
    assert np.isfinite(res["RMSE"])
    print("[OK] training + evaluation work (2-epoch GRU, RMSE =", round(res["RMSE"], 3), ")")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
