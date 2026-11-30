"""Scores (Performance): how often is each computer-brain right, where does it slip, can you trust its confidence?"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import store, viz
from ..theme import callout, chip, hero, kpi_row, look, pager, plot, say, slide_title, table


def _ci(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / max(n, 1))


def _s_acc(S, acc):
    mean = acc.mean(numeric_only=True)
    slide_title("How often is each computer-brain right?", "Tested on recordings from a different day, which the models never saw during learning.")
    kpi_row([("EEGNet", f"{mean['EEGNet test']:.0%}", f"average over people · κ = {mean['EEGNet kappa']:.2f}"),
             ("CSP+LDA", f"{mean['CSP+LDA test']:.0%}", f"average over people · κ = {mean['CSP+LDA kappa']:.2f}"),
             ("Best person (EEGNet)", f"S{int(acc.loc[acc['EEGNet test'].idxmax(), 'subject']):02d}", f"{acc['EEGNet test'].max():.0%} right"),
             ("Hardest person (EEGNet)", f"S{int(acc.loc[acc['EEGNet test'].idxmin(), 'subject']):02d}", f"{acc['EEGNet test'].min():.0%} right")])
    series = {"EEGNet": acc["EEGNet test"].values, "CSP+LDA": acc["CSP+LDA test"].values}
    fig = viz.grouped_bars([f"Person {int(s)}" for s in acc["subject"]], series, "Accuracy for each person (dashed line = just guessing)", colors={"EEGNet": viz.BLUE, "CSP+LDA": viz.ORANGE},
                           height=360, yrange=[0, 1], ytitle="Share of answers that were right", xtitle="Person (subject)")
    fig.add_hline(y=0.25, line_dash="dash", line_color="#80868b")
    fig.update_yaxes(tickformat=".0%")
    plot(fig, key="perf_acc")
    look("taller bar = right more often. With 4 movements, guessing gives 25% (dashed line).")
    st.caption(f"With about 288 test recordings, an accuracy near 60% could be off by ±{_ci(0.6, 288) * 100:.0f} points — small gaps between bars may just be luck.")
    with st.expander("See the numbers as a table"):
        show = acc.copy()
        show["subject"] = show["subject"].astype(int)
        table(show.round(3))
        st.download_button("download table (CSV)", show.to_csv(index=False).encode(), "accuracy_summary.csv", key="perf_dl")


def _s_conf(S):
    root, sid, cn = S["root"], S["sid"], S["cn"]
    slide_title("Where does it slip up?", "Each row is what was really imagined; each column is what the computer answered. A strong diagonal = mostly right.")
    c0, c1 = st.columns(2)
    scope = c0.radio("Whose recordings?", [f"Person {sid}", "Everybody"], horizontal=True, key="perf_scope")
    split = c1.radio("Which recordings?", ["test", "val"], horizontal=True, key="perf_split", format_func=lambda s: {"test": "Brand-new ones", "val": "Practice ones"}[s])
    cols = st.columns(2)
    for col, m in zip(cols, store.MODEL_KEYS):
        df = store.get_all_predictions(root, m) if scope.startswith("Every") else store.get_predictions(root, sid, m)
        df = df[df["split"] == split]
        cm = pd.crosstab(df["y_true"], df["y_pred"]).reindex(index=range(4), columns=range(4), fill_value=0).values
        with col:
            plot(viz.confusion_fig(cm, [viz.CLASS_PLAIN[c] for c in cn], True, f"{store.MODEL_SHORT[m]} · right {np.trace(cm) / max(cm.sum(), 1):.0%} of the time"), key=f"perf_cm_{m}")
            rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
            st.caption("Right for: " + " · ".join(f"{viz.CLASS_PLAIN[cn[i]]} {rec[i]:.0%}" for i in range(4)))
    look("dark squares on the diagonal = correct answers. Dark squares elsewhere = a movement that gets mixed up with another.")


def _s_cal(S):
    root, cn = S["root"], S["cn"]
    slide_title("Can I trust its confidence?", "When it says “I'm 80% sure”, is it really right 80% of the time?")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#80868b"), name="perfect honesty"))
    for m in store.MODEL_KEYS:
        df = store.get_all_predictions(root, m)
        df = df[df["split"] == "test"]
        conf = df[[f"prob_{c}" for c in cn]].max(1).values
        corr = df["correct"].values.astype(float)
        bins = np.linspace(0.25, 1.0, 7)
        ix = np.digitize(conf, bins) - 1
        xs, ys, ns = [], [], []
        for b in range(len(bins) - 1):
            mk = ix == b
            if mk.sum() >= 8:
                xs.append(conf[mk].mean()); ys.append(corr[mk].mean()); ns.append(int(mk.sum()))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=store.MODEL_SHORT[m], line=dict(color=store.MODEL_COLORS[m]), text=[f"n={n}" for n in ns]))
    fig.update_xaxes(title="How sure the computer said it was", range=[0.2, 1], gridcolor="#eef1f6", tickformat=".0%")
    fig.update_yaxes(title="How often it was really right", range=[0, 1], gridcolor="#eef1f6", tickformat=".0%")
    plot(viz._layout(fig, "Honesty check — all people, test recordings", 380), key="perf_cal")
    look("a perfectly honest computer follows the dashed diagonal. Below the line = over-confident (boasts); above = too modest.")
    say("Treat an answer with care when the computer isn't decisively sure.")


def _s_agree(S):
    root, cn = S["root"], S["cn"]
    slide_title("How often do the two agree?", "When two different methods disagree, the recording is probably hard or noisy.")
    pe, pc = store.get_all_predictions(root, "eegnet"), store.get_all_predictions(root, "csp_lda")
    pe, pc = pe[pe["split"] == "test"], pc[pc["split"] == "test"]
    mg = pe.merge(pc, on=["subject", "trial_id"], suffixes=("_e", "_c"))
    agree = (mg["y_pred_e"] == mg["y_pred_c"])
    both_ok = (mg["correct_e"] & mg["correct_c"])
    kpi_row([("They agree", f"{agree.mean():.0%}", "give the same answer"), ("Both right", f"{both_ok.mean():.0%}", ""),
             ("Only EEGNet right", f"{(mg['correct_e'] & ~mg['correct_c']).mean():.0%}", ""), ("Only CSP+LDA right", f"{(~mg['correct_e'] & mg['correct_c']).mean():.0%}", "")])
    ct = pd.crosstab(mg["y_pred_e"], mg["y_pred_c"]).reindex(index=range(4), columns=range(4), fill_value=0).values
    plot(viz.confusion_fig(ct, [viz.CLASS_PLAIN[c] for c in cn], False, "Answers side by side (number of recordings)", 360,
                           xtitle="CSP+LDA answered", ytitle="EEGNet answered"), key="perf_agree")
    look("diagonal = same answer. Off-diagonal = they disagree.")
    callout("tip", "Want to investigate?", "Open <b>Compare</b> and test a recording where they disagree.")


def render(S):
    hero("Scores ", "Honest numbers: how often is each computer-brain right, where does it slip, and can you trust how sure it sounds?",
         [chip("tested on a different day", "blue"), chip("guessing = 25%", "gray")])
    acc = store.accuracy_table(S["root"])
    if acc.empty:
        st.info("No scores found.")
        return
    pager("perf", [("Accuracy", lambda: _s_acc(S, acc)), ("Mix-ups", lambda: _s_conf(S)), ("Honesty", lambda: _s_cal(S)), ("Agreement", lambda: _s_agree(S))])