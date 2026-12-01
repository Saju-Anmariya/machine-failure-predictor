# Data

This project uses the **AI4I 2020 Predictive Maintenance Dataset**.

Download it with:

```bash
python scripts/download_data.py
```

This saves `data/ai4i2020.csv` (10,000 rows, about 510 KB). The CSV is not committed to git; the script re-downloads it.

If the download fails, get the file manually from one of these sources and save it as `data/ai4i2020.csv`:

- UCI: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Kaggle: search for "AI4I 2020 Predictive Maintenance Dataset"

## Columns

| Column | Meaning |
|---|---|
| UDI | Row ID (not used as a feature) |
| Product ID | Serial number (not used as a feature) |
| Type | Product quality variant: L (50%), M (30%), H (20%) |
| Air temperature [K] | Ambient temperature |
| Process temperature [K] | Temperature at the machine |
| Rotational speed [rpm] | Spindle speed |
| Torque [Nm] | Load on the spindle |
| Tool wear [min] | Minutes the current tool has been in use |
| Machine failure | **Target**: 1 if the machine failed |
| TWF, HDF, PWF, OSF, RNF | Failure mode flags: tool wear, heat dissipation, power, overstrain, random |

The failure-mode flags record *why* a machine failed, so they are only known after the failure. They are **not** used as model inputs because that would leak the answer into the model. They are only used to measure which failure types the model catches.

## Citation & license

> AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Original paper: S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, 2020.
