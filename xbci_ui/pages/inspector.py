"""Inside (Under the hood): browse the real learned numbers, one small topic at a time."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .. import analysis, signals, store, viz
from ..theme import arch_flow, callout, chip, hero, kpi_row, look, pager, plot, say, slide_title, table


# ============================================================================ EEGNet
def _e_over(S):
    root, sid, cn = S["root"], S["sid"], S["cn"]
    ls = store.get_layer_summary(root, sid)
    cfg = store.get_model_config(root, "eegnet", sid)
    stt = store.get_status(root, "eegnet", sid)
    n_par = sum(r["n_params"] for r in ls)
    slide_title("EEGNet at a glance", "A small artificial brain that learned its own filters from examples.")
    kpi_row([("Adjustable numbers", f"{n_par:,}", "what learning tuned"), ("Rounds of practice", str(stt.get("epochs_run")), f"best round: {stt.get('best_epoch')}"),
             ("Best practice score", f"{stt.get('best_val_acc', 0):.0%}", "on practice recordings")])
    arch_flow([("Signal", "22 × 513"), ("Rhythm filters", "8"), ("Scalp filters", "16"), ("Shrink", "÷4"), ("Combine", "16 maps"), ("Shrink", "÷8"), ("Vote", "256 → 4")])
    say("The signal goes through the stages from left to right. At the end there are 4 scores — one per movement.")
    if S["level"] != "Beginner":
        with st.expander("Layer table (shapes and number of parameters)"):
            df = pd.DataFrame(ls)
            df["output_shape"] = df["output_shape"].apply(lambda s: " × ".join(map(str, s)))
            df["parameter shapes"] = df["param_shapes"].apply(lambda d: ", ".join(f"{k}: {tuple(v)}" for k, v in d.items()))
            table(df[["name", "type", "output_shape", "n_params", "parameter shapes"]].rename(columns={"n_params": "parameters"}))
        with st.expander("Settings used for learning"):
            st.json(cfg, expanded=False)


def _e_rhythm(S):
    root, sid, ref = S["root"], S["sid"], S["ref"]
    lw = store.get_layer_weights(root, sid)
    tk, fr, resp = lw["derived__temporal_kernels"], lw["derived__freqs_hz"], lw["derived__temporal_freq_response"]
    slide_title("Rhythm filters ", "8 detectors, each tuned to a different brain-wave speed.")
    t1, t2 = st.tabs(["Which speeds each one likes", "The detector's shape"])
    with t1:
        fig = go.Figure()
        sel = fr <= 45
        for f in range(resp.shape[0]):
            fig.add_trace(go.Scatter(x=fr[sel], y=resp[f][sel], mode="lines", name=f"detector {f + 1}", showlegend=False))
        viz.add_band_shading(fig, signals.FREQ_BANDS, 45)
        fig.update_xaxes(title="Wave speed (Hz)")
        fig.update_yaxes(title="How much of that speed gets through")
        plot(viz._layout(fig, "Which wave speeds each detector lets through", 360), key="ins_tf")
        look("each line = one detector. A peak = the wave speed it listens to.")
        peaks = analysis.temporal_peak_freqs(root, sid)
        st.caption("Favourite speed of each detector: " + ", ".join(f"#{f + 1}: {peaks[f]:.1f} Hz" for f in range(tk.shape[0])))
    with t2:
        fig = go.Figure()
        t = np.arange(tk.shape[1]) / ref["sampling_frequency_hz"] * 1000
        for f in range(tk.shape[0]):
            fig.add_trace(go.Scatter(x=t, y=tk[f], mode="lines", name=f"detector {f + 1}"))
        fig.update_xaxes(title="Time offset (milliseconds)")
        fig.update_yaxes(title="Weight (what the detector learned)")
        plot(viz._layout(fig, "The 64 learned numbers of each detector", 360), key="ins_tk")
        look("a wave-shaped line means the detector looks for waves of that speed.")


def _e_scalp(S):
    root, sid, ref = S["root"], S["sid"], S["ref"]
    ch, pos = ref["channel_names_in_order"], ref["channel_positions_3d_m"]
    lw = store.get_layer_weights(root, sid)
    slide_title("Head spots ", "16 listeners, each paying attention to certain places on the head.")
    mode = st.radio("Show", ["Patterns (easier to read)", "Raw filter weights"], horizontal=True, key="ins_pm") if S["level"] != "Beginner" else "Patterns"
    vals = list(analysis.eegnet_spatial_patterns(root, sid)) if mode.startswith("Pat") else list(lw["derived__spatial_filters"])
    peaks = analysis.temporal_peak_freqs(root, sid)
    plot(viz.topomap_grid(vals, [f"#{i + 1} · ~{peaks[i // 2]:.0f} Hz" for i in range(len(vals))], ch, pos, ncols=4, height_per_row=225), key="ins_sp")
    look("heads seen from above (nose at top). Red/blue = places the listener pays attention to. A red patch beside a blue patch = 'compare these two areas'.")


def _e_decide(S):
    root, sid, cn = S["root"], S["sid"], S["cn"]
    lw = store.get_layer_weights(root, sid)
    pw = lw["conv_sep_point__weight"][:, :, 0, 0]
    Wc = lw["classifier__weight"]
    F2 = pw.shape[0]
    nb = Wc.shape[1] // F2
    slide_title("Mixing & voting ", "How the head spots are combined into clues, and how the clues vote for each movement.")
    t1, t2 = st.tabs(["Mixing the head spots", "Voting weights"])
    with t1:
        fig = go.Figure(go.Heatmap(z=pw, colorscale="RdBu_r", zmid=0, x=[f"#{i + 1}" for i in range(pw.shape[1])], y=[f"map {i + 1}" for i in range(F2)],
                                   colorbar=dict(thickness=10, title=dict(text="weight", side="right"))))
        fig.update_yaxes(autorange="reversed", title="Clue (feature map)")
        fig.update_xaxes(title="Head-spot listener")
        plot(viz._layout(fig, "How much each clue uses each head-spot listener", 420), key="ins_pw")
        look("red = the clue uses that listener a lot; blue = uses it with opposite sign.")
    with t2:
        fig = make_subplots(rows=1, cols=4, subplot_titles=[viz.CLASS_PLAIN[c] for c in cn], horizontal_spacing=0.05)
        m = np.abs(Wc).max()
        for c in range(4):
            fig.add_trace(go.Heatmap(z=Wc[c].reshape(F2, nb), colorscale="RdBu_r", zmin=-m, zmax=m, showscale=c == 3, colorbar=dict(thickness=8, title=dict(text="weight", side="right"))), row=1, col=c + 1)
            fig.update_yaxes(autorange="reversed", showticklabels=c == 0, title=dict(text="Clue (feature map)" if c == 0 else "", font=dict(size=10)), row=1, col=c + 1)
            fig.update_xaxes(title=dict(text="Time slice", font=dict(size=10)), row=1, col=c + 1)
        plot(viz._layout(fig, "How strongly each clue votes for each movement", 430, margin=dict(l=50, r=10, t=70, b=50)), key="ins_wc")
        look("red = this clue at this moment votes FOR the movement; blue = votes AGAINST.")
        if S["level"] != "Beginner":
            st.latex(r"z_c=\sum_{m=1}^{16}\sum_{t=1}^{16}W_{c,m,t}\,h_{m,t}+b_c")
            st.caption("Bias b = " + ", ".join(f"{viz.CLASS_PLAIN[cn[c]]}: {lw['classifier__bias'][c]:+.3f}" for c in range(4)))


def _e_browser(S):
    root, sid = S["root"], S["sid"]
    lw = store.get_layer_weights(root, sid)
    slide_title("Weight browser ", "Pick any stored list of numbers and look at it.")
    keys = [k for k in lw if not k.startswith("derived__") and lw[k].ndim >= 1]
    k = st.selectbox("Choose a stored set of numbers", keys, key="ins_key")
    a = lw[k]
    st.markdown(f"**shape** {tuple(a.shape)} · average {a.mean():.4f} · spread {a.std():.4f} · smallest {a.min():.4f} · biggest {a.max():.4f}")
    flat = a.reshape(a.shape[0], -1) if a.ndim > 1 else a[None]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Heatmap(z=flat, colorscale="RdBu_r", zmid=0, colorbar=dict(thickness=10, title=dict(text="value", side="right"))))
        fig.update_xaxes(title="Position within the row")
        fig.update_yaxes(title="Row")
        plot(viz._layout(fig, "Every number, as colours", 320), key="ins_wh")
    with c2:
        fig = go.Figure(go.Histogram(x=a.ravel(), nbinsx=40, marker_color=viz.BLUE))
        fig.update_xaxes(title="Value of the number")
        fig.update_yaxes(title="How many numbers")
        plot(viz._layout(fig, "How the numbers are spread", 320), key="ins_wd")
    st.download_button("download as CSV", pd.DataFrame(flat).to_csv(index=False).encode(), f"{k}.csv", key="ins_dl")


def _e_train(S):
    root, sid = S["root"], S["sid"]
    stt = store.get_status(root, "eegnet", sid)
    slide_title("How it learned ", "Practice makes perfect: the error goes down and the score goes up.")
    h = store.get_history(root, sid)
    if h.empty:
        st.info("No learning history found.")
        return
    be = stt.get("best_epoch")
    c1, c2 = st.columns(2)
    with c1:
        f = viz.line_multi(h["epoch"] + 1, {"training": h["train_loss"], "practice test": h["val_loss"]}, "Mistakes (lower is better)", "Round of practice (epoch)", "Mistake score (loss)",
                           colors={"training": viz.BLUE, "practice test": viz.ORANGE})
        if be:
            f.add_vline(x=be, line_dash="dot", annotation_text="best")
        plot(f, key="ins_h1")
    with c2:
        f = viz.line_multi(h["epoch"] + 1, {"training": h["train_acc"], "practice test": h["val_acc"]}, "Score (higher is better)", "Round of practice (epoch)", "Share of right answers",
                           colors={"training": viz.BLUE, "practice test": viz.ORANGE}, yrange=[0, 1])
        if be:
            f.add_vline(x=be, line_dash="dot", annotation_text="best")
        plot(f, key="ins_h2")
    look("if the 'training' line gets far better than the 'practice test' line, the model memorises instead of learning (over-fitting).")


# ============================================================================ CSP + LDA
def _c_over(S):
    root, sid = S["root"], S["sid"]
    p = store.get_csp_params(root, sid)
    stt = store.get_status(root, "csp_lda", sid)
    slide_title("CSP + LDA at a glance", "The classic recipe: find head patterns, measure their loudness, take a weighted vote.")
    kpi_row([("Virtual microphones", str(p["filters"].shape[0]), "head patterns kept"), ("Adjustable numbers", f"{p['filters'].size + p['lda_coef'].size + p['lda_intercept'].size:,}", "what learning tuned"),
             ("Score (train / practice)", f"{stt.get('train_acc', 0):.0%} / {stt.get('val_acc', 0):.0%}", "")])
    arch_flow([("Signal", "22 × 513"), ("Virtual mics", "8 × 22 mix"), ("Loudness", "8 numbers"), ("Vote", "weights 4 × 8"), ("Answer", "4 probabilities")])
    if S["level"] != "Beginner":
        with st.expander("Settings used for learning"):
            st.json(store.get_model_config(root, "csp_lda", sid), expanded=False)


def _c_filters(S):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    ch, pos = ref["channel_names_in_order"], ref["channel_positions_3d_m"]
    p = store.get_csp_params(root, sid)
    slide_title("Virtual microphones ", "Each head picture shows where one virtual microphone listens.")
    mode = st.radio("Show", ["Patterns (easier to read)", "Raw filter weights"], horizontal=True, key="ins_cm") if S["level"] != "Beginner" else "Patterns"
    arr = p["patterns"] if mode.startswith("Pat") else p["filters"]
    stats = analysis.csp_class_feature_stats(root, sid)
    best = [viz.CLASS_PLAIN[cn[int(np.argmax(stats["mean"][:, k]))]] for k in range(arr.shape[0])]
    plot(viz.topomap_grid(list(arr), [f"Mic {k + 1} · loudest for {best[k]}" for k in range(arr.shape[0])], ch, pos, ncols=4, height_per_row=235), key="ins_cspm")
    look("heads seen from above (nose at top). The title says which movement makes that microphone loudest.")


def _c_vote(S):
    root, sid, cn = S["root"], S["sid"], S["cn"]
    p = store.get_csp_params(root, sid)
    coef, b = p["lda_coef"], p["lda_intercept"]
    slide_title("The voting weights ", "How much each loudness number counts for each movement.")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = go.Figure(go.Heatmap(z=coef, x=[f"Mic {k + 1}" for k in range(coef.shape[1])], y=[viz.CLASS_PLAIN[c] for c in cn], colorscale="RdBu_r", zmid=0,
                                   text=np.round(coef, 2), texttemplate="%{text}", colorbar=dict(thickness=10, title=dict(text="weight", side="right"))))
        fig.update_yaxes(autorange="reversed", title="Movement")
        fig.update_xaxes(title="Virtual microphone")
        plot(viz._layout(fig, "Weight of each microphone for each movement", 360), key="ins_lda")
        look("red = a loud microphone makes this movement MORE likely; blue = LESS likely.")
    with c2:
        plot(viz.bars([viz.CLASS_PLAIN[c] for c in cn], b, "Starting bias of each movement", signed=True, height=360, ytitle="Bias (score before looking at the signal)", xtitle="Movement"), key="ins_b")
    if S["level"] != "Beginner":
        st.latex(r"z_c=\sum_{k=1}^{8}a_{c,k}f_k+b_c")
        c3, c4 = st.columns(2)
        with c3:
            fig = go.Figure(go.Heatmap(z=p["lda_covariance"], colorscale="Blues", colorbar=dict(thickness=10, title=dict(text="covariance", side="right"))))
            fig.update_yaxes(autorange="reversed", title="Virtual microphone")
            fig.update_xaxes(title="Virtual microphone")
            plot(viz._layout(fig, "How the 8 numbers vary together", 320), key="ins_cov")
        with c4:
            st.markdown("**How common each movement was in training**")
            table(pd.DataFrame({"movement": [viz.CLASS_PLAIN[c] for c in cn], "share": np.round(p["lda_priors"], 3)}))


# ============================================================================ page
def render(S):
    hero("Inside the models ", "Open the lid and look at the real numbers each computer-brain learned.",
         [chip(f"Person {S['sid']:02d}", "blue"), chip("every number is read from disk", "gray")])
    m = st.radio("Which computer-brain?", ["EEGNet", "CSP + LDA"], horizontal=True, key="ins_model")
    adv = S["level"] != "Beginner"
    if m.startswith(""):
        steps = [("Overview", lambda: _e_over(S)), ("Rhythms", lambda: _e_rhythm(S)), ("Head spots", lambda: _e_scalp(S)), ("Mixing & voting", lambda: _e_decide(S))]
        if adv:
            steps.append(("Number browser", lambda: _e_browser(S)))
        steps.append(("How it learned", lambda: _e_train(S)))
        pager("ins_e", steps)
    else:
        pager("ins_c", [("Overview", lambda: _c_over(S)), ("Microphones", lambda: _c_filters(S)), ("Voting weights", lambda: _c_vote(S))])