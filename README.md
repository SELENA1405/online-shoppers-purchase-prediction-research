# Predicting Online Purchases from Browsing Sessions

Can we predict whether an online shopper will buy something, just from how they browse the website? This project answers that with **logistic regression** and a **random forest** on 12,330 real e-commerce sessions. It also shows why a feature that predicts "too well" had to be left out (**target leakage**), and studies a research question: **does a model trained on earlier months still work on later months?**

**Deliverables:** an end-to-end analysis notebook, a reproducible research experiment and a multi-page **Streamlit** app.
**Tools:** Python · pandas · scikit-learn · matplotlib / seaborn · Altair · Streamlit

## About this project

I built this project for a university Machine Learning course (Year 3), including the data analysis, the modelling and evaluation, and the Streamlit app.

I did the [research experiment](#research-question-does-the-model-hold-up-over-time) separately from the course project, because I am personally interested in the research. The original course version is in [online-shoppers-purchase-prediction](https://github.com/SELENA1405/online-shoppers-purchase-prediction).

**Author:** San Ja Nar

Developed with AI assistance (Claude by Anthropic).

## Key results

Test set: 2,466 unseen sessions, 382 of them buyers. All models were trained **without `PageValues`**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline ("nobody buys") | 0.845 | 0.00 | 0.00 | 0.00 | 0.50 |
| Logistic regression | 0.636 | 0.26 | **0.74** | 0.39 | 0.74 |
| **Random forest** (final model) | 0.745 | **0.31** | 0.54 | **0.40** | **0.76** |

- **Behaviour predicts purchases better than chance, but only moderately.** The random forest finds about half of all buyers, and the sessions it flags buy at twice the average rate (31% vs 15.5%).
- **Accuracy is misleading.** The baseline is the "most accurate" model but finds zero buyers, because only 15.5% of sessions end in a purchase.
- **Top signals:** exit rate, time on product pages and number of product pages, plus seasonality (November converts best).
- **Leakage check:** `PageValues` alone separates buyers almost perfectly. 81% of buyers have a value above 0, vs 11% of non-buyers. It reflects pages on the way to checkout, so it was analysed but excluded from training.

## Research question: does the model hold up over time?

**How well does a purchase prediction model trained on earlier months work on later months?** A shop would train on past sessions and predict future ones, but a random split mixes all months and may look too good.

**Method:** train on February–October (7,605 sessions) and test on November–December (4,725), then compare with random splits of the same data and sizes, repeated with 10 seeds. Settings and cut-offs are chosen with cross-validation on the training data only, without `PageValues`.

| Model | ROC-AUC, random splits | ROC-AUC, time split | Change |
|---|---|---|---|
| Majority baseline | 0.500 | 0.500 | 0.000 |
| Logistic regression | 0.756 | **0.717** | −0.039 |
| Random forest | **0.778** | 0.693 | −0.085 |

**Result:** the models still beat guessing on later months, but random splits were too optimistic.

- The random forest loses the most, and its lead over logistic regression disappears.
- November and December are not simply harder: models from the random splits still reach 0.760 (random forest) and 0.748 (logistic regression) on those months.
- Part of the drop comes from the `Month` feature, because November and December never appear in the training data. Without `Month`, the drop is smaller (0.054 and 0.023) but still there.

### Follow-up: is the forest overfitting?

**Partly.** I tested this in three ways, training and tuning on earlier months only:

| Model (ROC-AUC) | Training | Validation | Random splits | Nov–Dec | Drop |
|---|---|---|---|---|---|
| Forest, min. 3 sessions per leaf | 0.997 | 0.781 | 0.781 | 0.695 | 0.086 |
| Forest, max. depth 5 | 0.816 | 0.766 | 0.766 | 0.720 | 0.047 |
| Logistic regression (C = 0.1) | 0.762 | 0.747 | 0.757 | 0.717 | 0.040 |

- **Simpler forests hold up better.** Limiting the depth brings the forest level with logistic regression on November–December.
- **It is not ordinary overfitting.** Flexible forests still validate better inside February–October, so the earlier months would not have pointed to the simpler one. The extra detail stops working when behaviour shifts.
- **Logistic regression is not better in general.** When each month from June to December is predicted from the months before it, the forest scores higher in 5 of 7. With November in the training data, it wins December (0.764 vs 0.730).

**Limitations:** this is one shop, one year and one time split. The later months are also the holiday season, so "later" and "holiday" cannot be separated. June to October have only 29–115 buyers each, so single-month results are uncertain. Several forest settings were compared on November–December, so the simple forest would need testing on new data.

These scores differ slightly from the key results above, which use an 80/20 split and untuned models.

**Reproduce it** (after the setup in [How to run](#how-to-run)):

```bash
python -m src.time_split_experiment           # full run, about 10 minutes on a 10-core laptop
python -m src.time_split_experiment --check   # about 1 minute: reruns one seed and compares it with the saved results
python -m src.overfitting_check                # follow-up tests, uses 2 processes by default
```

The results are saved in `reports/results/`. The app's **Research** page only reads these files.

## Data

**Online Shoppers Purchasing Intention Dataset:** 12,330 sessions from one online shop over one year, each from a different user. There are 17 features and the target `Revenue` (15.5% positive). There are no missing values and no identifiable private information.

> Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
>
> Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0

The CSV is included at `data/raw/online_shoppers_intention.csv`, unchanged from UCI, so the project runs without downloads.

| Type | Columns |
|---|---|
| Numeric | Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay |
| Categorical | Month, VisitorType, Weekend, and the integer-coded OperatingSystems, Browser, Region, TrafficType |
| Target | Revenue (True/False) |

## Approach

The main notebook is `notebooks/02_full_analysis.ipynb`.

1. **Understand the data:** variables, sample size and limitations, privacy check.
2. **Data quality and EDA:** missing values, duplicates, skewed values; purchase rates by month and visitor type; buyer vs non-buyer behaviour.
3. **Leakage analysis:** `PageValues` is analysed but excluded from the models.
4. **Preparation:** stratified 80/20 train/test split (`random_state=42`). Preprocessing runs inside scikit-learn pipelines: one-hot encoding, plus `log1p` and scaling for logistic regression.
5. **Models:** majority-class baseline, logistic regression and random forest. The two real models use `class_weight="balanced"` to handle the 15.5% minority class and are compared with 5-fold stratified cross-validation.
6. **Evaluation on the held-out test set:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices and ROC curves.
7. **Interpretation:** feature importance and coefficients, main findings, limitations, and ethics (privacy, fairness, manipulation, over-trust).

## Streamlit app

The app is a multi-page companion to the notebook, with the same models and results, plus the research experiment. Its pages are:

- **Home:** short answer, key numbers and findings
- **Dataset**
- **Data Exploration**
- **PageValues & Leakage**
- **Methodology**
- **Model Evaluation**
- **Drivers & Interpretation**
- **Try a Prediction:** enter a session and get both models' predictions
- **Research:** time split vs random splits, from saved results
- **Limitations & Ethics**

## Project layout

```
.
├── data/
│   └── raw/online_shoppers_intention.csv   # original data, never edited
├── notebooks/
│   ├── 01_starter_analysis.ipynb           # early starter notebook
│   └── 02_full_analysis.ipynb              # main analysis notebook
├── reports/figures/                        # exported plots (recreated by the notebook)
├── reports/results/                        # saved results of the research experiment
├── src/
│   ├── shoppers.py                         # helper functions + early model comparison script
│   ├── time_split_experiment.py            # research experiment: time split vs random splits
│   └── overfitting_check.py                # follow-up: is the random forest overfitting?
├── streamlit_app.py                        # Streamlit entry point (page navigation)
├── app_pages/                              # one file per app page + common.py (data, models, charts)
├── .streamlit/config.toml                  # app theme
├── requirements.txt
└── README.md
```

## How to run

### Locally
```bash
git clone <repo-url>
cd online-shoppers-purchase-prediction-research
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
- **Notebook:** open `notebooks/02_full_analysis.ipynb` in VS Code or Jupyter, choose the `.venv` kernel and click **Run All**. It takes under a minute.
- **App:** run `streamlit run streamlit_app.py`, then open the *Local URL* it prints. The first load trains the models in about 20 seconds.

### Google Colab
1. Open https://colab.research.google.com, go to the **GitHub** tab, paste this repo's URL and open `notebooks/02_full_analysis.ipynb`.
2. Click **Runtime → Run all**. If the repo isn't cloned, the notebook downloads the CSV from UCI, or asks you to upload it.

### Reproducibility note
Use **scikit-learn 1.9 or newer**; the results above were produced with scikit-learn 1.9.1.

With version 1.8 or older, the random forest ranks sessions equally well (ROC-AUC ≈ 0.76). However, it gives lower probabilities, so at the 0.5 cut-off it finds far fewer buyers (recall ≈ 0.35 instead of 0.54). The notebook's setup cell and the app both warn if the installed version is too old.

All randomness is fixed: `random_state=42` in the main analysis and seeds 0–9 in the research experiment. Tested with Python 3.13, pandas 3.1, scikit-learn 1.9.1, and Streamlit 1.51 and 1.67.
