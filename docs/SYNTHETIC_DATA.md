# Standalone synthetic student cohort

## Reproduction

Run from the repository root on Linux with CPython 3.12 and the pinned reference dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m student_performance.synthetic
```

The exporter always generates 1,000 rows with NumPy's `default_rng(42)`. It writes `artifacts/synthetic/synthetic_students.csv` and `artifacts/synthetic/synthetic_students_summary.md` as UTF-8 with LF line endings. Both names must be free. Repeat in a clean checkout with the same environment to reproduce the files byte for byte. The report records the CSV SHA-256. The separate research CLI and notebook retain their original simulation and defaults.

The exporter draws every row from the equations below and reads no survey files. The output directory is Git-ignored and separate from the real-data directories described in [the real-data procedure](REAL_DATA.md). The CSV has only the ten documented features, the target `next_score`, and the per-row label `data_source=synthetic`. It contains no row index, identifiers, contact details, or free text. To validate a copy for modeling, first verify the provenance label, then select the existing schema explicitly:

```python
import pandas as pd
from student_performance.data import FEATURES, validate

exported = pd.read_csv("artifacts/synthetic/synthetic_students.csv")
if not exported["data_source"].eq("synthetic").all():
    raise ValueError("Expected synthetic provenance on every row")
data = validate(exported[[*FEATURES, "next_score"]])
X, y = data[FEATURES], data["next_score"]
```

## Data-generating assumptions

`Normal(μ, σ)` uses a mean and standard deviation. `Gamma(k, θ)` uses shape and scale. An indicator is 1 when its condition holds and 0 otherwise. Random draws are independent conditional on their stated inputs.

| Quantity | Assumed distribution or rule |
| --- | --- |
| Grade | Shuffle a balanced allocation of 250 students to each grade from 8 to 11. |
| Sector | Equal probability of Azerbaijani or Russian. |
| Aptitude `A` | `Normal(0, 1)`, shared by the two exam equations and excluded from the CSV. |
| Study days `D` | `Binomial(7, p)` where each student's `p ~ Beta(4, 2.8)`. |
| Weekly study hours `H` | Zero when `D = 0`, otherwise `Gamma(2D, 1.25)` clipped to 0–60 hours. Before clipping the conditional mean is `2.5D` hours. |
| Study consistency `C` | Completed planned sessions follow `Binomial(D, 0.76)` assuming at most one such session per study day. Counts 0–2 map to low (0), 3–4 to medium (1), and 5–7 to high (2). |
| Practice frequency `P` | Practice days follow `Binomial(D, q)` where `q ~ Beta(2.2, 1.8)`. A count of 0 in the modeled week maps to rarely (0), 1–6 to weekly (1), and 7 to daily (2). |
| Sleep `S` | `Normal(7.5, 1)` clipped to 3–12 hours per night. |
| Attendance `T` | `Normal(89, 9)` clipped to 30–100 percentage points. |
| Tutoring `U` | `Bernoulli(0.35)`, exported as no (0) or yes (1). |

The simulator uses these exam equations, with both scores clipped to 0–300:

```text
previous_score = clip(155 + 42A + prior_error, 0, 300)
next_score     = clip(151 + 27A + 1.10(H - 10) + 0.42(T - 89)
                      + 2.5C + 3P + 4U - 2(S - 8)^2 + next_error, 0, 300)

prior_error ~ Normal(0, 22)
next_error  ~ Normal(0, 31)
```

The two exam errors are independent of each other and of the predictors. Study days influence the modeled result through hours, consistency and practice. Grade and sector have no direct score coefficient. Shared aptitude links the two scores. Its unobserved component and the upcoming exam noise allow students with similar study habits to score differently. The sleep term peaks at eight hours by assumption. The coefficients encode simulated relationships and have no causal interpretation.

After score generation, independent 4% masks hide eligible predictor cells. Grade and the target are complete. Previous scores for grade 8 are always blank, and previous scores for grades 9–11 are subject to the same random mask as other eligible cells. Masking is independent of `next_score`. All predictors are generated before the upcoming outcome, and the provenance label and target are excluded from `FEATURES`.

## Report and limitations

The report uses sample standard deviations, observed-value quantiles, per-field missing percentages over all rows, and distributions over observed values. Pearson correlations use pairwise complete observations and cover numeric fields and the target. Nominal and ordinal category frequencies are reported as counts and shares. The overlap counts use illustrative cutoffs and depend on the chosen simulation and seed.

This cohort uses arbitrary coefficients, balanced grades and sectors, simplified study behavior, and random survey missingness. It assumes independent students with a common score scale and has no school, classroom, household, or year effects. Score clipping can create piles at the endpoints. A typical week is only a proxy for the survey recall period, and the practice and consistency categories simplify actual behavior. These choices have not been calibrated against real surveys or exam results. The data can exercise the modeling workflow, and any resulting metrics measure recovery of patterns in this simulation. Accuracy, fairness, and suitability for use with real students require separate validation on appropriately collected real data.
