"""Compare: ONE brain signal -> BOTH computer-brains -> do they agree, and do they reason alike?"""
import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import analysis, explain_ui, inputs_ui, signals, store, viz
from ..theme import big_answer, callout, chip, goto, hero, kpi_row, look, pager, plot, say, slide_title, table

CHOOSE = "1. Pick a signal"


def _sig(*parts):
    h = hashlib.md5()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else str(p).encode())
    return h.hexdigest()


def decisive_table(a, ref, root, sid, cn, k=4):
    p, q = a["pred"], int(np.argsort(-a["probs"])[1])
    bd = a["breakdown"]
    rows = []
    if a["model"] == "csp_lda":
        diff = bd["contrib"][p] - bd["contrib"][q]
        for i in np.argsort(-np.abs(diff))[:k]:
            rows.append({"clue": f"Virtual microphone {i + 1}", "its value": f"{bd['features'][i]:+.2f}",
                         "weight": f"{bd['coef'][p, i] - bd['coef'][q, i]:+.2f}", "vote for the winner": f"{diff[i]:+.2f}"})
    else:
        diff = bd["contrib"][p] - bd["contrib"][q]
        nb = bd["n_bins"]
        flat = diff.reshape(-1)
        peaks = analysis.temporal_peak_freqs(root, sid)
        for j in np.argsort(-np.abs(flat))[:k]:
            m, t = divmod(int(j), nb)
            top_in = int(np.argmax(np.abs(bd["pointwise"][m])))
            rows.append({"clue": f"Feature map {m + 1}, {t * 4 / nb:.1f}–{(t + 1) * 4 / nb:.1f} s (≈{peaks[top_in // bd['D']]:.0f} Hz waves)",
                         "its value": f"{bd['h'][j]:+.2f}", "weight": f"{bd['Wc'][p, j] - bd['Wc'][q, j]:+.3f}", "vote for the winner": f"{diff.reshape(-1)[j]:+.2f}"})
    return pd.DataFrame(rows)


def _mini_card(a, cn, true, col_hex):
    pred = cn[a["pred"]]
    conf, _ = explain_ui.confidence_label(a["probs"])
    ok = ""
    if true:
        ok = chip("correct", "ok") if true == pred else chip("wrong", "")
    sure = {"high": "very sure ", "moderate": "fairly sure ", "low": "not very sure "}[conf]
    st.markdown(f'<div class="xb-card" style="border-top:5px solid {col_hex};text-align:center"><div class="small-muted">{store.MODEL_LABELS[a["model"]]}</div>'
                f'<div style="font-size:2.4rem">{viz.CLASS_EMOJI.get(pred, "")}</div>'
                f'<div style="font-size:1.5rem;font-weight:500;color:{col_hex}">{viz.CLASS_PLAIN.get(pred, pred)}</div>'
                f'<div>{a["probs"][a["pred"]]:.0%} · {sure} {ok}</div></div>', unsafe_allow_html=True)


def _settings():
    ss = st.session_state
    return ss.get("cmp_tmode", "each computer-brain's own answer"), ss.get("cmp_tcls")


def _go_run():
    st.session_state["cmp_do_run"] = True
    goto("cmp", "Do they agree?")


# ----------------------------------------------------------------------------- slides
def _s_choose(S):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    slide_title("Pick one brain signal", "Both computer-brains will receive exactly the same signal.")
    inp = inputs_ui.render_signal_builder(root, sid, ref, "cmp", cn)
    if inp is None:
        st.session_state.pop("cmp_inp", None)
        return
    st.session_state["cmp_inp"] = inp
    if S["level"] != "Beginner":
        with st.expander("Advanced: which answer should the explanations be about?"):
            tmode = st.radio("Explain …", ["each computer-brain's own answer", "the true movement (needs a real recording)", "one movement I choose, for both"], key="cmp_tmode")
            st.selectbox("Movement", [viz.CLASS_PLAIN[c] for c in cn], key="cmp_tcls", disabled=not tmode.startswith("one"))
            st.caption("If they disagree, explaining *different* movements makes the pictures hard to compare. Choosing one removes that problem.")
    res = st.session_state.get("cmp_res")
    if res and res["sig"] != _cur_sig(S):
        callout("warn", "You changed the signal", "The next slides still show the old signal. Press the button to update them.")
    st.button("▶  Ask both computer-brains", type="primary", key="cmp_run", on_click=_go_run)
    st.caption("It takes a few seconds.")


def _cur_sig(S):
    inp = st.session_state.get("cmp_inp")
    if inp is None:
        return None
    tm, tc = _settings()
    return _sig(inp["x"], S["sid"], tm, tc)


def _compute(S):
    inp = st.session_state.get("cmp_inp")
    if inp is None:
        return
    root, sid, cn = S["root"], S["sid"], S["cn"]
    tm, tc = _settings()
    if tm.startswith("each"):
        mode, ci = "predicted", None
    elif tm.startswith("the true"):
        mode, ci = ("class", cn.index(inp["true"])) if inp["true"] else ("predicted", None)
    else:
        mode, ci = "class", [viz.CLASS_PLAIN[c] for c in cn].index(tc or viz.CLASS_PLAIN[cn[0]])
    with st.spinner("Both computer-brains are thinking …"):
        A = {m: analysis.analyze(root, m, sid, inp["x"], mode, ci, 32, 3) for m in store.MODEL_KEYS}
    st.session_state["cmp_res"] = dict(A=A, inp=inp, sig=_sig(inp["x"], sid, tm, tc))


def _s_agree(S, R):
    cn = S["cn"]
    A, inp = R["A"], R["inp"]
    ea, eb, true = A["eegnet"], A["csp_lda"], inp["true"]
    agree = ea["pred"] == eb["pred"]
    slide_title("Do they agree?", inp["desc"])
    pn = lambda i: viz.CLASS_PLAIN[cn[i]]
    if agree:
        st.markdown(f'<div class="xb-verdict agree">Yes! Both say <b>{pn(ea["pred"])}</b>'
                    + (f" — and that is {'correct' if true == cn[ea['pred']] else 'wrong'} (truth: {viz.CLASS_PLAIN[true]})" if true else "") + "</div>", unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="xb-verdict disagree">No! EEGNet says <b>{pn(ea["pred"])}</b>, CSP+LDA says <b>{pn(eb["pred"])}</b>'
                    + (f" (truth: {viz.CLASS_PLAIN[true]})" if true else "") + "</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        _mini_card(ea, cn, true, store.MODEL_COLORS["eegnet"])
        plot(viz.prob_bar(ea["probs"], cn, cn[ea["pred"]], true, color=store.MODEL_COLORS["eegnet"], height=240, title="EEGNet: how sure about each movement"), key="cmp_p1")
    with c2:
        _mini_card(eb, cn, true, store.MODEL_COLORS["csp_lda"])
        plot(viz.prob_bar(eb["probs"], cn, cn[eb["pred"]], true, color=store.MODEL_COLORS["csp_lda"], height=240, title="CSP+LDA: how sure about each movement"), key="cmp_p2")
    look("each bar is how much that computer-brain believes in one movement.")
    if inp["notes"]:
        st.caption("Changes you made to the signal: " + ", ".join(inp["notes"]))
    c1, c2 = st.columns(2)
    c1.button("Try another signal", key="cmp_again", on_click=goto, args=("cmp", CHOOSE), use_container_width=True)


def _s_think(S, R):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    A = R["A"]
    ea, eb = A["eegnet"], A["csp_lda"]
    slide_title("How does each one think?", "Two very different recipes.")
    if S["level"] == "Beginner":
        df = pd.DataFrame({"": ["How it finds clues", "Where on the head", "Which brain rhythm", "How it decides"],
                           "EEGNet": ["learns them by itself", "16 learned head spots", "8 learned rhythm detectors", "adds up 256 learned clues"],
                           "CSP + LDA": ["clues designed by scientists", "8 virtual microphones", "a fixed 4–38 Hz filter", "adds up 8 loudness numbers"]})
        table(df)
        say("EEGNet is like a student who figures out the rules alone. CSP+LDA is like following a recipe written by experts.")
    else:
        nparam = sum(r["n_params"] for r in store.get_layer_summary(root, sid))
        df = pd.DataFrame({
            "": ["Features", "Spatial information", "Rhythm information", "Decision rule", "Adjustable numbers", "Explanation exactness"],
            "EEGNet": ["learned end-to-end (256 deep features)", "16 learned spatial filters", "8 learned temporal filters", "linear layer → softmax", f"{nparam:,}", "approximate (gradients)"],
            "CSP + LDA": ["8 hand-designed log band-power numbers", "8 CSP spatial filters", "fixed 4–38 Hz pre-filter; power only", "linear discriminant → softmax", f"{8 * 22 + 4 * 8 + 4:,}", "exact for the final stage"]})
        table(df)
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**What decided EEGNet**")
        table(decisive_table(ea, ref, root, sid, cn))
    with t2:
        st.markdown("**What decided CSP+LDA**")
        table(decisive_table(eb, ref, root, sid, cn))
    look("each row is one clue. 'vote for the winner' > 0 means it pushed toward the winning movement.")


def _s_looked(S, R):
    ref, cn = S["ref"], S["cn"]
    A = R["A"]
    ea, eb = A["eegnet"], A["csp_lda"]
    ch, pos, fs = ref["channel_names_in_order"], ref["channel_positions_3d_m"], ref["sampling_frequency_hz"]
    Ea, Eb = ea["expl"], eb["expl"]
    T = Ea["time_importance"].size
    slide_title("Where did each one look?", "Same spots on the head? Same moments? Same rhythms?")
    cols = {"EEGNet": store.MODEL_COLORS["eegnet"], "CSP+LDA": store.MODEL_COLORS["csp_lda"]}
    t1, t2, t3, t4 = st.tabs(["Where on the head", "When", "Which rhythm", "Rhythm × moment"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            plot(viz.topomap(Ea["channel_signed"], ch, pos, f"EEGNet · evidence for '{viz.CLASS_PLAIN[cn[ea['target']]]}'", height=360, colorbar_title="◀ against | for ▶"), key="cmp_t1")
        with c2:
            plot(viz.topomap(Eb["channel_signed"], ch, pos, f"CSP+LDA · evidence for '{viz.CLASS_PLAIN[cn[eb['target']]]}'", height=360, colorbar_title="◀ against | for ▶"), key="cmp_t2")
        look("heads seen from above (nose at top). Red = supported the answer, blue = argued against it.")
        li_a, li_b = signals.lateralization_index(Ea["channel_importance"], ch), signals.lateralization_index(Eb["channel_importance"], ch)
        kpi_row([("EEGNet leans", "right side" if li_a > 0.1 else "left side" if li_a < -0.1 else "the middle", f"index {li_a:+.2f}"),
                 ("CSP+LDA leans", "right side" if li_b > 0.1 else "left side" if li_b < -0.1 else "the middle", f"index {li_b:+.2f}")])
        st.caption(f"Top electrodes — EEGNet: {', '.join(signals.top_channels(Ea['channel_importance'], ch, 4))} · CSP+LDA: {', '.join(signals.top_channels(Eb['channel_importance'], ch, 4))}")
    with t2:
        plot(viz.time_curves({"EEGNet": Ea["time_importance"] / Ea["time_importance"].max(), "CSP+LDA": Eb["time_importance"] / Eb["time_importance"].max()}, fs, T,
                             "When did each one find its evidence?", smooth=16, vspan=(1.0, 4.0), colors=cols, ytitle="How much that moment mattered (1 = most)"), key="cmp_time")
        look("x = seconds after the cue, y = how much that moment mattered (each curve scaled to its own maximum).")
    with t3:
        plot(viz.grouped_bars(signals.BAND_NAMES, {"EEGNet": Ea["freq_importance"], "CSP+LDA": Eb["freq_importance"]}, "Which brain rhythm mattered?",
                              colors=cols, ytitle="Score drop if this rhythm is removed", xtitle="Brain rhythm (band)"), key="cmp_band")
        look("tall bar = the answer got much weaker without that rhythm = that rhythm is important.")
    with t4:
        c1, c2 = st.columns(2)
        with c1:
            plot(viz.tf_heat(Ea["tf_importance"], signals.BAND_NAMES, fs, T, "EEGNet"), key="cmp_tf1")
        with c2:
            plot(viz.tf_heat(Eb["tf_importance"], signals.BAND_NAMES, fs, T, "CSP+LDA"), key="cmp_tf2")
        look("x = time, y = rhythm. Bright = that rhythm at that moment was important.")


def _s_alike(S, R):
    xc, cn = S["xc"], S["cn"]
    A = R["A"]
    ea, eb = A["eegnet"], A["csp_lda"]
    Ea, Eb = ea["expl"], eb["expl"]
    slide_title("How alike are their reasons?", "1 = exactly the same reasons · 0 = unrelated · below 0 = opposite.")
    pack = lambda E: {k: np.asarray(E[k])[None] for k in ["channel_importance", "window_importance", "freq_importance", "tf_importance", "ig"]}
    sim = xc.explanation_similarity(pack(Ea), pack(Eb), 8).iloc[0]
    items = [("channel_pearson", "Head spots"), ("channel_top5_overlap", "Top-5 electrodes"), ("time_window_pearson", "Timing"), ("freq_band_pearson", "Rhythms"), ("attr_map_pearson", "Spot × time")]
    cols = st.columns(5)
    for col, (k, lab) in zip(cols, items):
        with col:
            plot(viz.gauge(None if pd.isna(sim[k]) else float(sim[k]), lab, -1, 1), key=f"cmp_g_{k}")
    mean_sim = float(np.nanmean([sim[k] for k, _ in items]))
    agree = ea["pred"] == eb["pred"]
    if agree:
        callout("ok" if mean_sim > 0.5 else "warn", "Same answer — same reasons?", f"Average similarity: <b>{mean_sim:.2f}</b>. " +
                ("They mostly used the same evidence." if mean_sim > 0.5 else "Their evidence only partly overlaps: <b>the same answer does not mean the same reasons.</b>"))
    else:
        callout("warn", "Different answers", f"Average similarity of their reasons: <b>{mean_sim:.2f}</b>. Check the previous slides to see which one looked in a more sensible place.")


def _s_typical(S, R):
    root, sid = S["root"], S["sid"]
    slide_title("Is that typical?", "What happened across all the test recordings.")
    comp = store.get_comparison_all(root)
    if comp.empty:
        st.info("No saved comparison records found.")
        return
    scope = st.radio("Look at", [f"Subject {sid:02d} only", "All subjects"], horizontal=True, key="cmp_scope")
    c = comp if scope.startswith("All") else comp[comp["subject"] == sid]
    c = c.copy()
    c["category"] = np.where(c["agree"], np.where(c["eegnet_correct"], "agree · both correct", "agree · both wrong"), "disagree")
    cols = ["channel_pearson", "channel_top5_overlap", "time_window_pearson", "freq_band_pearson", "attr_map_pearson"]
    g = c.groupby("category")[cols].mean()
    nice = {"channel_pearson": "head spots", "channel_top5_overlap": "top-5 overlap", "time_window_pearson": "timing", "freq_band_pearson": "rhythms", "attr_map_pearson": "spot × time"}
    fig = go.Figure()
    pal = {"agree · both correct": viz.GREEN, "agree · both wrong": viz.RED, "disagree": viz.GRAY}
    for cat in g.index:
        fig.add_trace(go.Bar(x=[nice[k] for k in cols], y=g.loc[cat].values, name=f"{cat} (n={int((c['category'] == cat).sum())})", marker_color=pal[cat]))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.2))
    fig.update_xaxes(title="What we compared")
    fig.update_yaxes(title="How alike their reasons are (1 = identical)", gridcolor="#eef1f6")
    plot(viz._layout(fig, f"The two models agree on {c['agree'].mean():.0%} of {len(c)} recordings", 360), key="cmp_ds")
    look("each group of bars is one kind of similarity; colours = whether the two models agreed and were right.")
    ag, dis = c[c["agree"]], c[~c["agree"]]
    gap = ag["channel_pearson"].mean() - dis["channel_pearson"].mean()
    verdict = ("Agreeing on the *answer* says little about agreeing on the *reasons*." if (np.isnan(gap) or gap < 0.1)
               else "Models that agree on the answer also share somewhat more of their evidence — but far from all of it.")
    say(f"When both agree, their head-spot similarity is **{ag['channel_pearson'].mean():.2f}**; when they disagree it is **{dis['channel_pearson'].mean():.2f}**. {verdict}")


def _s_stories(S, R):
    cn = S["cn"]
    slide_title("The full story of each model", "Pick one computer-brain and walk through its reasoning.")
    m = st.radio("Which one?", store.MODEL_KEYS, format_func=lambda k: store.MODEL_LABELS[k], horizontal=True, key="cmp_story_model")
    ctx = dict(root=S["root"], sid=S["sid"], model=m, x=R["inp"]["x"], a=R["A"][m], ref=S["ref"], class_names=cn, true_label=R["inp"]["true"], level=S["level"], key=f"cmp_{m}", edited=R["inp"]["edited"])
    explain_ui.render_story(ctx)


# ----------------------------------------------------------------------------- page
def render(S):
    if st.session_state.pop("cmp_do_run", False):
        _compute(S)
    hero("Compare the two computer-brains ", "Give <b>one</b> signal to <b>EEGNet</b> and <b>CSP+LDA</b>. Do they agree? Do they think alike?",
         [chip("same signal", "blue"), chip("two recipes", "gray"), chip("one step at a time", "gray")])
    R = st.session_state.get("cmp_res")
    steps = [(CHOOSE, lambda: _s_choose(S)),
             ("Do they agree?", lambda: _s_agree(S, R)),
             ("How they think", lambda: _s_think(S, R)),
             ("Where they looked", lambda: _s_looked(S, R)),
             ("How alike?", lambda: _s_alike(S, R)),
             ("Is it typical?", lambda: _s_typical(S, R))]
    if S["level"] != "Beginner":
        steps.append(("Full stories", lambda: _s_stories(S, R)))
    pager("cmp", steps, unlocked=len(steps) - 1 if R else 0, locked_msg="Pick a signal and press “Ask both computer-brains” first.")