# QA report conventions

Generated quality-assurance outputs use these stable paths so commands, CI and
documentation refer to the same files.

| Area | Path | Produced with |
|---|---|---|
| Test coverage | `reports/coverage.xml` | `pytest --cov=plant_disease_diagnosis --cov-report=xml` |
| Ruff report | `reports/ruff_report.txt` | `ruff check` output |
| Pylint report | `reports/pylint_report.txt` | `pylint plant_disease_diagnosis` output |
| Notebook linting | `reports/pynblint_report.txt` | Pynblint on `notebooks/1.0-ln-eda.ipynb` |
| Data validation (Great Expectations) | `reports/gx_data_docs/` | GX Data Docs site |
| Data quality (Deepchecks) | `reports/deepchecks_data.html` | Deepchecks vision data suite |
| Model validation (Deepchecks) | `reports/deepchecks_model.html` | Deepchecks vision model suite |
| Energy tracking | `reports/energy_emissions.csv` | CodeCarbon emissions log |

Generated evaluation and field outputs already use their existing names
(`eval_*`, `field_*`, `selection.json`, `figures/`).
