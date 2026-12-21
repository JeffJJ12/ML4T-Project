# Archive: midterm scripts (setup v1)

These scripts are from the midterm version of the project (October to November 2026). They are kept only as a record. They are **not** part of the final setup (v4), and they do not produce any number in the final report.

They use the old split, where everything before 2022-01-01 was training and validation and 2022-2023 was the holdout. Charts made with them mark the holdout start at 2022. That is wrong for the final setup, where the holdout is 2025-01-02 to 2026-11-30.

| Script | What it did at the midterm |
|---|---|
| 02_ridge_regression.py | Ridge model and SPY/GLD IC (the midterm IC of 0.164) |
| 03_lightgbm.py | LightGBM model and IC |
| 04_holdout_test.py | Old 2022-2024 "locked holdout" backtest and chart |
| 05_cost_sweep.py | Old cost sweep |
| 06_sharpe_and_dsr.py | Old Sharpe confidence interval and Deflated Sharpe |
| 07_risk_and_shap.py | Old VaR/CVaR and the LightGBM SHAP chart |
| backtest.py | Old backtest helper |
| OLD_basemodel.py | First base model |

The final pipeline is the numbered scripts `01_data_collection.py` and `08_check_ic.py` to `20_headline_table.py` in the repository root, plus `common.py`. Each of these old scripts expects to be run from the repository root, so if you want to rerun one, copy it back there first.
