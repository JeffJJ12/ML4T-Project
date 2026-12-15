# Pre-registration (setup v4)
Holdout window: 2025-01-01 to 2026-11-30 (sealed, run once).
Confirmatory test: Ridge strategy net Sharpe with 95% CI, and SPY IC with HAC 95% CI.
Reporting rule: if the Sharpe interval includes zero the outcome is reported as "never resolved". No changes to the model or rules after the holdout run.
Frozen files (hashes):
2849771caacbe7c39c646ebe3f9e036673123ef5292dc4ce87bb3b3e924c3a33  frozen_config.json
01c17123e91160435d8b4399c26c444f131fee96dbb0d104cf779f338a754cd4  setup.yaml
dfdbe3ef66b7a7aa58c2bc9c1da0025c  ml_features_dataset.parquet
