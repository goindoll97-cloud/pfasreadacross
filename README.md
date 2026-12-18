# PFAS uncertainty-aware adaptive quantitative read-across

Research prototype for Daphnia magna 48-hour EC50 (mg/L). The aim is to integrate uncertain experimental observations with structural analogues without treating predictions as corrected experimental truth.

No real experimental data are included. This public repository contains code and explicitly synthetic examples only. See docs/METHODS.md for assumptions, limitations and validation protocol.

## Quick start (Python 3.10–3.12)

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python pfas_readacross.py audit --data data/example_synthetic.csv --out outputs/audit
python pfas_readacross.py cv --data data/example_synthetic.csv --out outputs/demo_cv
python pfas_readacross.py estimate --data data/example_synthetic.csv --targets data/example_targets.csv --out outputs/demo_estimate
```

Place private original data under data/private/ (ignored by Git). See docs/DATA.md for the input contract. All example concentrations are invented, not measured or suitable for scientific conclusions. Real-data training and validation are pending.
