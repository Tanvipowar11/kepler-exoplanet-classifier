# 🪐 Kepler Objects of Interest Classifier

Predicting whether a signal detected by NASA's Kepler Space Telescope is a
**real exoplanet** or a **false positive**, using the labeled Kepler
Objects of Interest (KOI) dataset from the NASA Exoplanet Archive.

Real astronomical data. One CSV. One afternoon.

## What this is

Kepler stared at ~150,000 stars for years, looking for the tiny brightness
dip caused by a planet passing in front of its star. Every candidate dip
became a "Kepler Object of Interest" (KOI), and astronomers eventually
labeled each one as a **CONFIRMED** planet, a **CANDIDATE** still under
review, or a **FALSE POSITIVE** (eclipsing binary star, instrumental
noise, etc).

This project trains a Random Forest classifier on the transit and stellar
measurements (orbital period, transit depth/duration, signal-to-noise,
host star temperature and radius, etc.) to predict that label — i.e. to
do, in a simplified way, what the Kepler vetting pipeline and astronomers
did by hand.

## Project structure

```
.
├── data/                    # put the downloaded CSV here (not committed)
│   └── README.md
├── outputs/                 # generated plots land here
├── src/
│   └── kepler_classifier.py # main script: load, clean, train, evaluate
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting the data

1. Go to the NASA Exoplanet Archive's cumulative KOI table:
   https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative
2. Click **Download Table** → format **CSV** → download.
3. Save it as `data/cumulative.csv`.

The dataset is not bundled in this repo since it's a third-party dataset
that NASA updates periodically — always download the current version.

## Setup

```bash
git clone https://github.com/<your-username>/kepler-koi-classifier.git
cd kepler-koi-classifier
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
cd src
python kepler_classifier.py
```

This will:
- Load and clean `data/cumulative.csv`
- Filter to `CONFIRMED` vs `FALSE POSITIVE` (binary classification by default)
- Train a class-balanced Random Forest on 11 transit/stellar features
- Print an accuracy score and full precision/recall/F1 classification report
- Save `outputs/confusion_matrix.png` and `outputs/feature_importance.png`

## Configuration

A few flags at the top of `kepler_classifier.py`:

| Flag | Default | Effect |
|---|---|---|
| `BINARY_MODE` | `True` | `True` = CONFIRMED vs FALSE POSITIVE only. `False` = 3-class, includes CANDIDATE. |
| `INCLUDE_FP_FLAGS` | `False` | Whether to include the Kepler pipeline's own false-positive flags as features. These make the task much easier since they're derived from the same process that assigns the label — kept off by default for a more honest model. |

## Features used

| Feature | Meaning |
|---|---|
| `koi_period` | Orbital period (days) |
| `koi_duration` | Transit duration (hours) |
| `koi_depth` | Transit depth (ppm) |
| `koi_prad` | Planet radius (Earth radii) |
| `koi_teq` | Equilibrium temperature (K) |
| `koi_insol` | Insolation flux (Earth flux) |
| `koi_model_snr` | Transit signal-to-noise ratio |
| `koi_steff` | Stellar effective temperature (K) |
| `koi_slogg` | Stellar surface gravity |
| `koi_srad` | Stellar radius (solar radii) |
| `koi_impact` | Impact parameter |

## Results

On a held-out 20% test split (binary mode, `INCLUDE_FP_FLAGS=False`):

- **Accuracy: 92.8%**
- False positives correctly identified: 899/968 (92.9%)
- Confirmed planets correctly identified: 510/550 (92.7%)
- 40 real planets missed, 69 false positives mistaken for planets

`koi_prad` (planet radius) is the strongest predictor by a clear margin —
implausibly large "planets" are usually eclipsing binary stars, a classic
false-positive source. `koi_model_snr` (signal-to-noise) is second — a
cleaner transit signal is more likely to be real. `koi_period`,
`koi_impact`, and `koi_depth` round out the top five. Stellar properties
(`koi_steff`, `koi_srad`, `koi_slogg`) matter least, which makes sense
since they describe the host star rather than the transit signal itself.

See `outputs/confusion_matrix.png` and `outputs/feature_importance.png`
after running.

## Possible extensions

- Try `GradientBoostingClassifier` / XGBoost and compare
- Hyperparameter tuning with `GridSearchCV`
- Treat it as 3-class (including `CANDIDATE`) and inspect which
  candidates the model is most/least confident about
- Look specifically at the misclassified false positives — many of the
  genuinely ambiguous cases are ones astronomers debated too

## Data source

NASA Exoplanet Archive, operated by the California Institute of
Technology, under contract with NASA under the Exoplanet Exploration
Program: https://exoplanetarchive.ipac.caltech.edu/

## License

MIT
