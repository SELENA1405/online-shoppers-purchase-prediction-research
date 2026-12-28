"""Research page: displays the saved results of src/time_split_experiment.py and
src/overfitting_check.py (trains nothing)."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.common import MODEL_NAMES, footer, next_page
from src.overfitting_check import COMPLEXITY_PATH, PERIODS_PATH
from src.time_split_experiment import META_PATH, RUNS_PATH

SPLITS = {"Random": "Random split", "Time": "Time split (test on Nov–Dec)"}
SPLIT_COLORS = alt.Scale(domain=list(SPLITS.values()), range=["#2a78d6", "#eb6834"])

st.title("Research: Does the Model Hold Up Over Time?")

if not all(p.exists() for p in (RUNS_PATH, META_PATH, COMPLEXITY_PATH, PERIODS_PATH)):
    st.error("Saved results are missing. Create them with `python -m src.time_split_experiment` and "
             "`python -m src.overfitting_check`.")
    st.stop()

runs, meta = pd.read_csv(RUNS_PATH), json.loads(META_PATH.read_text())
n_seeds = len(meta["seeds"])
main = runs[runs.with_month & (runs.tested_on == "All test sessions")]
mean = main.groupby(["model", "split"])[["roc_auc", "f1"]].mean()
nov_dec = runs[runs.with_month & (runs.tested_on == "Nov-Dec test sessions")].groupby("model").roc_auc.mean()
no_month = runs[~runs.with_month & (runs.tested_on == "All test sessions")].groupby(["model", "split"]).roc_auc.mean()
RF, LR = "Random forest", "Logistic regression"
auc = mean.roc_auc
ci = meta["time_split_auc_95ci"]

st.info(f"**Question:** How well does a purchase prediction model trained on earlier months work on later months?\n\n"
        f"**Short answer:** it still beats guessing, but it works less well than a random split suggests. The random "
        f"forest's ROC-AUC falls from **{auc[RF, 'Random']:.2f}** to **{auc[RF, 'Time']:.2f}**, and logistic "
        f"regression's from **{auc[LR, 'Random']:.2f}** to **{auc[LR, 'Time']:.2f}**.")

st.header("Why it matters")
st.write("A shop would train a model on past sessions and use it on future ones. A random split mixes all months, so "
         "the model has already seen November and December sessions when it is tested on them. That can make it look "
         "better than it would be in real use, especially as shopping behaviour changes in the holiday season.")

st.header("How I tested it")
st.markdown(f"""
- **Time split:** train on February–October ({meta['n_train']:,} sessions), test on November–December ({meta['n_test']:,}).
- **Random splits:** the same data and the same train and test sizes, but sessions are assigned at random. Repeated
  with {n_seeds} seeds.
- **Models:** majority baseline, logistic regression and random forest, all **without `PageValues`** (target leakage).
- **Training data only:** settings were tuned and probability cut-offs chosen (best F1) with 5-fold cross-validation
  inside the training data.
- **Main measure: ROC-AUC**, how well a model ranks buyers above non-buyers (0.5 = guessing). F1 and precision are harder
  to compare here, because they rise when buyers are more common: {meta['test_purchase_rate']:.1%} of the November–December
  test sessions end in a purchase, against {meta['overall_purchase_rate']:.1%} in the random test sets.
""")

st.header("Results")
table = pd.DataFrame({
    "ROC-AUC, random": auc.unstack()["Random"], "ROC-AUC, time": auc.unstack()["Time"],
    "Change": auc.unstack()["Time"] - auc.unstack()["Random"],
    "F1, random": mean.f1.unstack()["Random"], "F1, time": mean.f1.unstack()["Time"],
}).loc[MODEL_NAMES]
table.index.name = "Model"
st.dataframe(table.style.format("{:.3f}").format("{:+.3f}", subset=["Change"]), width="stretch")
st.caption(f"Averages over {n_seeds} seeds. In the time split the test sessions never change; the seed only affects "
           "cross-validation folds and the random forest.")

points = main.assign(Split=main.split.map(SPLITS))
base = alt.Chart(points).encode(
    x=alt.X("roc_auc:Q", title="ROC-AUC on the test set (0.5 = guessing)", scale=alt.Scale(domain=[0.45, 0.85])),
    y=alt.Y("Split:N", sort=list(SPLITS.values()), title=None, axis=None),
    color=alt.Color("Split:N", scale=SPLIT_COLORS, legend=alt.Legend(orient="top", title=None, labelLimit=300)))
dots = base.mark_circle(size=80, opacity=0.45).encode(
    tooltip=[alt.Tooltip("model:N", title="Model"), "Split:N", alt.Tooltip("seed:Q", title="Seed"),
             alt.Tooltip("roc_auc:Q", title="ROC-AUC", format=".3f")])
labels = base.transform_aggregate(avg="mean(roc_auc)", right="max(roc_auc)", groupby=["Split", "model"]).mark_text(
    align="left", dx=12, fontSize=13).encode(
    x="right:Q", text=alt.Text("avg:Q", format=".3f"), color=alt.value("#1a202c"))
chart = alt.layer(dots, labels).properties(height=70, width=480).facet(
    row=alt.Row("model:N", sort=MODEL_NAMES, title=None,
                header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=13)), spacing=8)
st.altair_chart(chart, width="content")
st.caption("One dot per seed; the number is the average.")

st.header("What I found")
st.markdown(f"""
- **Random splits were too optimistic.** ROC-AUC drops by {auc[RF, 'Random'] - auc[RF, 'Time']:.3f} for the random forest and
  {auc[LR, 'Random'] - auc[LR, 'Time']:.3f} for logistic regression when they are tested on later months.
- **The better model changes.** The random forest wins on random splits, but logistic regression is slightly ahead on
  the time split ({auc[LR, 'Time']:.3f} vs {auc[RF, 'Time']:.3f}). The
  follow-up below looks at why.
- **November and December are not just harder months.** Models from the random splits, scored only on their
  November–December test sessions, still reach {nov_dec[RF]:.3f} (random forest) and {nov_dec[LR]:.3f} (logistic regression).
  So most of the drop comes from not having trained on those months.
- **The `Month` feature explains part of it.** November and December never appear in the time split's training data. Without
  `Month`, the random forest's drop shrinks to {no_month[RF, 'Random'] - no_month[RF, 'Time']:.3f} and logistic regression's
  to {no_month[LR, 'Random'] - no_month[LR, 'Time']:.3f}, but neither disappears.
- **F1 can mislead.** For logistic regression it *rises* on the time split ({mean.f1[LR, 'Random']:.2f} to
  {mean.f1[LR, 'Time']:.2f}) although ranking gets worse, because buyers are more common in the test months.
""")

st.header("Follow-up: is the forest overfitting?")
comp = pd.read_csv(COMPLEXITY_PATH)
comp = comp[comp.with_month].set_index("config")
periods = pd.read_csv(PERIODS_PATH)
tuned = periods[periods.forest == RF].set_index("test_month")
simple = periods[periods.forest == "Simple forest"].set_index("test_month")
single = tuned.drop(index="Nov+Dec")
flexible, small, logistic = comp.loc["Forest, leaf 3"], comp.loc["Forest, depth 5"], comp.loc["Logistic, C=0.1"]
st.write("**Partly.** The forest learned details of the earlier months that did not carry over to November, and simpler "
         "forests lose less. But logistic regression is not better on later months in general.")

st.subheader("Simpler forests hold up better in November–December")
shown = {"Forest, leaf 3": "Forest, min. 3 sessions per leaf", "Forest, leaf 10": "Forest, min. 10 per leaf",
         "Forest, leaf 30": "Forest, min. 30 per leaf", "Forest, leaf 100": "Forest, min. 100 per leaf",
         "Forest, depth 5": "Forest, max. depth 5", "Logistic, C=0.1": "Logistic regression (C = 0.1)"}
view = comp.loc[list(shown), ["train_auc", "cv_auc", "gap", "random_split_auc", "later_months_auc", "drop"]].rename(
    index=shown, columns={"train_auc": "Training", "cv_auc": "Validation", "gap": "Gap",
                          "random_split_auc": "Random split", "later_months_auc": "Nov–Dec", "drop": "Drop"})
view.index.name = "Model"
st.dataframe(view.style.format("{:.3f}"), width="stretch")
st.caption("ROC-AUC. Training and validation: 5-fold cross-validation inside February–October. Gap = training minus "
           "validation. Drop = random split minus Nov–Dec. Random split and Nov–Dec are averages over 5 seeds.")
st.markdown(f"""
- **The forest has a much bigger gap** ({flexible.gap:.3f} vs {logistic.gap:.3f}). A large gap is normal for forests, so it
  is a warning sign rather than proof.
- **Making the forest simpler helps on later months.** With a maximum depth of 5 it scores {small.later_months_auc:.3f} instead of
  {flexible.later_months_auc:.3f} on November–December, level with logistic regression ({logistic.later_months_auc:.3f}).
- **The earlier months would not have told me to do this.** Inside February–October the flexible forests validate better
  ({flexible.cv_auc:.3f} vs {small.cv_auc:.3f}), even when each month is predicted from the months before it. So this is not
  ordinary overfitting: the extra detail is useful in the earlier months, but it stops working when behaviour shifts.
""")

st.subheader("Logistic regression does not win every month")
x = alt.X("low:Q", title="ROC-AUC difference: logistic regression minus forest", scale=alt.Scale(domain=[-0.1, 0.1]))
rows = alt.Chart(single.reset_index()).encode(
    y=alt.Y("test_month:N", sort=list(single.index), title="Test month"),
    tooltip=[alt.Tooltip("test_month:N", title="Test month"), alt.Tooltip("buyers:Q", title="Buyers"),
             alt.Tooltip("lr_auc:Q", title="Logistic regression", format=".3f"),
             alt.Tooltip("forest_auc:Q", title="Random forest", format=".3f"),
             alt.Tooltip("lr_minus_forest:Q", title="Difference", format="+.3f")])
zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#718096", strokeDash=[4, 4]).encode(x="x:Q")
st.altair_chart((zero + rows.mark_rule(strokeWidth=2, color="#2a78d6").encode(x=x, x2="high:Q")
                 + rows.mark_circle(size=90, color="#2a78d6", opacity=1).encode(x="lr_minus_forest:Q")
                 ).properties(height=260), width="stretch")
st.caption("Each test month is predicted by models tuned and trained on all months before it. Right of the dashed line, "
           "logistic regression is better. Lines are 95% intervals from resampling the test sessions.")
st.markdown(f"""
- **The forest scores higher in {(single.lr_minus_forest < 0).sum()} of {len(single)} test months.** Logistic regression is ahead
  only in {" and ".join({"Aug": "August", "Nov": "November"}.get(m, m) for m in single.index[single.lr_minus_forest > 0])}.
- **Once November is in the training data, the forest wins December** ({tuned.forest_auc["Dec"]:.3f} vs
  {tuned.lr_auc["Dec"]:.3f}). This suggests its problem is an unfamiliar kind of month, not later months in general.
- **Months differ a lot.** Both models are close to guessing in September and October (0.55–0.60), and June to October
  have only {single.buyers[:5].min()}–{single.buyers[:5].max()} buyers each, so those results are uncertain.
""")

st.header("Limitations")
st.markdown(f"""
- **One shop, one year, one time split.** The test months are also the holiday season, so I cannot separate "later" from
  "holiday". Several years of data would be needed.
- **The time split has one test set.** Resampling its sessions gives 95% ROC-AUC intervals of {ci[RF][0]:.2f}–{ci[RF][1]:.2f}
  (random forest) and {ci[LR][0]:.2f}–{ci[LR][1]:.2f} (logistic regression), using the first seed.
- **Only months are recorded**, not dates or the year. I assume February–October came before November–December.
- **I compared several forest settings on November–December.** That explains the drop, but it is not a fair way to pick a
  final model. The simple forest would need testing on new data.
- **January and April are missing**, and features describe the whole session, so live prediction would be harder.
""")
st.caption("Code: `src/time_split_experiment.py` and `src/overfitting_check.py`. Saved results: `reports/results/`.")

footer()
next_page("limits", "Limitations & Ethics")
