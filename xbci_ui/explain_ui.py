"""Renders the step-by-step 'why did the model predict this?' story for ONE model."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import analysis, signals, store, viz
from .theme import arch_flow, big_answer, callout, chip, kpi_row, look, pager, plot, say, slide_title, step_header, table

CLASS_HINT = {
    "left_hand": "imagining the **left hand** — expected to change brain rhythms mostly over the **right** motor cortex (around C4), because each hemisphere controls the opposite side of the body.",
    "right_hand": "imagining the **right hand** — expected to change brain rhythms mostly over the **left** motor cortex (around C3).",
    "feet": "imagining the **feet** — the foot area lies deep in the mid-line of the motor cortex, so changes are expected near **Cz**.",
    "tongue": "imagining the **tongue** — a small, less clearly lateralised representation, usually the hardest class to separate.",
}
LEVELS = ["Beginner", "Intermediate", "Expert"]


def lv(level, b, i=None, e=None):
    """Return text by audience level (falls back to the previous level)."""
    i = b if i is None else i
    e = i if e is None else e
    return {"Beginner": b, "Intermediate": i, "Expert": e}[level]


def confidence_label(p):
    s = np.sort(p)[::-1]
    margin = s[0] - s[1]
    if s[0] >= 0.8:
        return "high", margin
    if s[0] >= 0.5:
        return "moderate", margin
    return "low", margin


def prediction_card(a, class_names, true_label, key):
    """Big, friendly answer: emoji + plain words + one chart."""
    pred = class_names[a["pred"]]
    conf, margin = confidence_label(a["probs"])
    col = store.MODEL_COLORS[a["model"]]
    em = viz.CLASS_EMOJI.get(pred, "")
    sure = {"high": "very sure ", "moderate": "fairly sure ", "low": "not very sure "}[conf]
    sub = f"{store.MODEL_SHORT[a['model']]} is {sure} ({a['probs'][a['pred']]:.0%})"
    if true_label:
        sub += "  ·  correct!" if true_label == pred else f"  ·  the person really imagined: {viz.CLASS_PLAIN.get(true_label, true_label)}"
    big_answer(em, f"I think they imagined moving the <span style='color:{col}'>{viz.CLASS_PLAIN.get(pred, pred)}</span>", sub)
    plot(viz.prob_bar(a["probs"], class_names, pred, true_label, color=col, height=250), key=f"{key}_prob")
    look("each bar is how much the computer believes in one movement. The tallest bar is its answer.")
    return conf


# ----------------------------------------------------------------------------- shared bits
def _axis(fig, xt=None, yt=None, **kw):
    if xt:
        fig.update_xaxes(title=xt, **kw)
    if yt:
        fig.update_yaxes(title=yt, **kw)
    return fig


def _pn(c):
    return viz.CLASS_PLAIN.get(c, str(c).replace("_", " "))


# ----------------------------------------------------------------------------- CSP + LDA internals (3 slides)
def _csp_common(ctx):
    a, bd, ref = ctx["a"], ctx["a"]["breakdown"], ctx["ref"]
    cn = ctx["class_names"]
    p, q = a["pred"], int(np.argsort(-a["probs"])[1])
    diff = bd["contrib"][p] - bd["contrib"][q]
    return a, bd, ref, cn, p, q, diff, np.argsort(-np.abs(diff))[:3]


def _csp_filters(ctx):
    a, bd, ref, cn, p, q, diff, top = _csp_common(ctx)
    level, key = ctx["level"], ctx["key"]
    ch, pos, fs = ref["channel_names_in_order"], ref["channel_positions_3d_m"], ref["sampling_frequency_hz"]
    K = bd["features"].size
    slide_title("Step 1 · Listening with 'virtual microphones'", "Instead of 22 separate electrodes, the model mixes them into 8 smart listeners.")
    say("Each virtual microphone listens to one *pattern* on the head — like a microphone array that makes one voice loud and the rest quiet.")
    st.markdown(lv(level,
        "Each head picture shows **which electrodes** one listener pays attention to. Red = listens closely, blue = listens in the opposite way.",
        "Each row of the CSP matrix **W** (8×22) is a spatial filter. Multiplying W by the EEG gives 8 *virtual channels* whose variance differs most between classes.",
        "$\\mathbf{s}(t)=\\mathbf{W}\\mathbf{x}(t),\\;\\mathbf{W}\\in\\mathbb{R}^{8\\times22}$. Filters maximise $\\frac{\\mathbf w^\\top\\Sigma_{c}\\mathbf w}{\\mathbf w^\\top(\\Sigma_{c}+\\Sigma_{\\bar c})\\mathbf w}$ "
        "(multi-class: approximate joint diagonalisation). Topographies are **patterns** $\\mathbf A=\\mathrm{pinv}(\\mathbf W)$ (Haufe et al. 2014), not raw filter weights."))
    names = [f"CSP {k + 1}" + (" " if k in top else "") for k in range(K)]
    plot(viz.topomap_grid(list(bd["patterns"]), names, ch, pos, ncols=4, show_names=False, height_per_row=215), key=f"{key}_csp_pat")
    look("each little head seen from above (nose at the top). marks the 3 listeners that mattered most for this answer.")
    plot(viz.heat_signal(bd["virtual_channels"], [f"CSP {k + 1}" for k in range(K)], fs, "What each virtual microphone heard in this recording", height=270, y_title="Virtual microphone", cbar="loudness (µV)"), key=f"{key}_csp_vc")
    look("rows = the 8 virtual microphones, left→right = time. Strong red or blue = a loud moment.")


def _csp_power(ctx):
    a, bd, ref, cn, p, q, diff, top = _csp_common(ctx)
    level, key = ctx["level"], ctx["key"]
    K = bd["features"].size
    stats = analysis.csp_class_feature_stats(ctx["root"], ctx["sid"])
    slide_title("Step 2 · How loud was each listener?", "Every virtual microphone is squeezed into ONE number: its average loudness.")
    say("The black diamonds are THIS recording. The coloured bars are what each movement usually looks like. The computer picks the movement whose bars the diamonds resemble.")
    fig = go.Figure()
    for c in range(len(cn)):
        fig.add_trace(go.Bar(x=[f"CSP {k + 1}" for k in range(K)], y=stats["mean"][c], name=_pn(cn[c]),
                             error_y=dict(type="data", array=stats["std"][c], visible=True, thickness=1),
                             marker_color=viz.CLASS_COLORS[cn[c]], opacity=0.55 if c != p else 0.95))
    fig.add_trace(go.Scatter(x=[f"CSP {k + 1}" for k in range(K)], y=bd["features"], mode="markers", name="THIS recording",
                             marker=dict(symbol="diamond", size=14, color="black", line=dict(color="white", width=1.5))))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.15))
    _axis(fig, "Virtual microphone (CSP component)", "Loudness (log band power)", gridcolor="#eef1f6")
    plot(viz._layout(fig, "This recording (◆) compared with what each movement usually looks like", 360), key=f"{key}_csp_feat")
    look("x-axis = the 8 listeners, y-axis = how loud each one was. Coloured bars = typical value for each movement (whiskers = normal wiggle).")
    if level != "Beginner":
        st.latex(r"f_k=\log\Big(\tfrac{1}{T}\sum_{t=1}^{T} s_k(t)^2\Big)")
        st.markdown(lv(level, "", "If a diamond sits near the predicted class's bar for a component with a large LDA weight, that component pushes the decision toward that class.",
                       "LDA assumes Gaussian classes with a shared covariance, so the log-posterior is linear in $\\mathbf f$; components with large $|a_{c,k}-a_{c',k}|$ dominate."))


def _csp_vote(ctx):
    a, bd, ref, cn, p, q, diff, top = _csp_common(ctx)
    level, key = ctx["level"], ctx["key"]
    K = bd["features"].size
    slide_title("Step 3 · The vote", f"**{_pn(cn[p])}** beat the runner-up **{_pn(cn[q])}**. Which clues decided it?")
    say("Every number gets a 'weight' (how important it is). Green bars voted for the winner, red bars voted for the runner-up.")
    names_f = [f"CSP {k + 1}" for k in range(K)] + ["starting bias"]
    vals = np.append(diff, bd["intercept"][p] - bd["intercept"][q])
    plot(viz.contrib_bar(names_f, vals, f"Why '{_pn(cn[p])}' beat '{_pn(cn[q])}'", topn=9, ytitle="Clue (virtual microphone)"), key=f"{key}_csp_contrib")
    look("each bar is one clue. Bars to the right (green) pushed toward the winner; bars to the left (red) pushed toward the runner-up. Longer = more important.")
    if level != "Beginner":
        st.latex(r"z_c=\sum_{k=1}^{8}a_{c,k}\,f_k+b_c,\qquad P(c)=\frac{e^{z_c}}{\sum_j e^{z_j}}")
        rows = [{"movement": _pn(cn[c]), "score z": round(float(bd["scores"][c]), 2), "probability": f"{a['probs'][c]:.1%}"} for c in range(len(cn))]
        table(pd.DataFrame(rows))
        terms = " + ".join(f"({bd['coef'][p, k]:+.2f})({bd['features'][k]:+.2f})" for k in top)
        st.code(f"z = {terms} + … + ({bd['intercept'][p]:+.2f})\n  = {bd['scores'][p]:+.2f}", language="text")
        st.caption(f"Recomputed by hand vs the saved model: max error {bd['max_err_vs_model']:.1e} → the explanation is exact for this model.")
        with st.expander("Show the full weight table"):
            df = pd.DataFrame(bd["coef"], index=[_pn(c) for c in cn], columns=[f"CSP {k + 1}" for k in range(K)])
            df["intercept"] = bd["intercept"]
            table(df.round(3).reset_index().rename(columns={"index": "movement"}))


# ----------------------------------------------------------------------------- EEGNet internals (4 slides)
def _layer_journey(acts, fs, cn, logits, key):
    A = lambda n: np.asarray(acts[n])
    panels = [
        ("1 · rhythm filters", np.abs(A("conv_temporal")).mean(1), "Rhythm filter", fs),
        ("2 · scalp filters", A("act1")[:, 0, :], "Scalp filter", fs),
        ("3 · shrink ÷4", A("pool1")[:, 0, :], "Scalp filter", fs / 4),
        ("4 · combine", A("act2")[:, 0, :], "Feature map", fs / 4),
        ("5 · shrink ÷8", A("pool2")[:, 0, :], "Feature map", fs / 32),
    ]
    fig = make_subplots(rows=2, cols=3, subplot_titles=[p[0] for p in panels] + ["6 · final scores"], horizontal_spacing=0.09, vertical_spacing=0.2)
    for i, (t, M, lab, f) in enumerate(panels):
        r, c = i // 3 + 1, i % 3 + 1
        fig.add_trace(go.Heatmap(z=M, x=np.arange(M.shape[1]) / f, colorscale="RdBu_r", zmid=0, showscale=False,
                                 hovertemplate=f"{lab} %{{y}}, t=%{{x:.2f}}s: %{{z:.2f}}<extra></extra>"), row=r, col=c)
        fig.update_yaxes(autorange="reversed", title=dict(text=lab, font=dict(size=10)), row=r, col=c)
        fig.update_xaxes(title=dict(text="Time (s)", font=dict(size=10)), row=r, col=c)
    fig.add_trace(go.Bar(x=[_pn(c) for c in cn], y=logits, marker_color=[viz.GREEN if v == logits.max() else "#bdc1c6" for v in logits]), row=2, col=3)
    fig.update_xaxes(title=dict(text="Movement", font=dict(size=10)), row=2, col=3)
    fig.update_yaxes(title=dict(text="Score", font=dict(size=10)), row=2, col=3)
    fig.update_annotations(font_size=12)
    fig.update_layout(showlegend=False)
    plot(viz._layout(fig, None, 560, margin=dict(l=50, r=10, t=40, b=45)), key=f"{key}_journey")


def _eeg_common(ctx):
    a, bd, ref = ctx["a"], ctx["a"]["breakdown"], ctx["ref"]
    cn, root, sid = ctx["class_names"], ctx["root"], ctx["sid"]
    p, q = a["pred"], int(np.argsort(-a["probs"])[1])
    return a, bd, ref, cn, root, sid, p, q


def _eeg_rhythm(ctx):
    a, bd, ref, cn, root, sid, p, q = _eeg_common(ctx)
    level, key = ctx["level"], ctx["key"]
    lw = store.get_layer_weights(root, sid)
    slide_title("Step 1 · Which brain rhythms?", f"The first layer has {lw['derived__temporal_kernels'].shape[0]} tiny detectors. Each listens for one speed of brain wave.")
    say("Brain waves come in speeds — slow ones and fast ones. Each detector is like a radio dial tuned to one speed.")
    st.markdown(lv(level, "", "Layer `conv_temporal` has 8 kernels of 64 samples (0.5 s at 128 Hz). Their frequency responses show which rhythms each filter passes — typically around mu (8–13 Hz) and beta (13–30 Hz) for motor imagery.",
                   "$h_f(t)=\\sum_{\\tau}k_f(\\tau)\\,x(t-\\tau)$ applied per electrode; BN follows. Peak frequencies are read from the magnitude response."))
    fr, resp = lw["derived__freqs_hz"], lw["derived__temporal_freq_response"]
    sel = fr <= 45
    fig = go.Figure()
    for f in range(resp.shape[0]):
        fig.add_trace(go.Scatter(x=fr[sel], y=resp[f][sel], mode="lines", name=f"detector {f + 1}", showlegend=False))
    viz.add_band_shading(fig, signals.FREQ_BANDS, 45)
    _axis(fig, "Wave speed (Hz = waves per second)", "How much of that speed the detector lets through", gridcolor="#eef1f6")
    plot(viz._layout(fig, "The 8 rhythm detectors (one line each)", 340), key=f"{key}_tfr")
    look("each line is one detector. Where a line peaks is the wave speed it listens to. Coloured zones are named brain-rhythm bands.")


def _eeg_scalp(ctx):
    a, bd, ref, cn, root, sid, p, q = _eeg_common(ctx)
    level, key = ctx["level"], ctx["key"]
    ch, pos = ref["channel_names_in_order"], ref["channel_positions_3d_m"]
    D = bd["D"]
    lw = store.get_layer_weights(root, sid)
    peaks = analysis.temporal_peak_freqs(root, sid)
    slide_title("Step 2 · Where on the head?", "The second layer learns 16 'scalp listeners' — spots on the head to pay attention to.")
    say("Red and blue on the head picture show which electrodes a listener compares. A red patch next to a blue patch means 'compare these two areas'.")
    pats = analysis.eegnet_spatial_patterns(root, sid)
    titles = [f"#{i + 1} · ~{peaks[i // D]:.0f} Hz" for i in range(pats.shape[0])]
    mode = st.radio("Show", ["Patterns (easier to read)", "Raw filter weights"], horizontal=True, key=f"{key}_pat_mode") if level != "Beginner" else "Patterns"
    vals = list(pats) if mode.startswith("Pat") else list(lw["derived__spatial_filters"])
    plot(viz.topomap_grid(vals, titles, ch, pos, ncols=4, height_per_row=215), key=f"{key}_dw")
    look("each head is seen from above (nose at the top). Title = listener number and the wave speed it works with.")
    if level == "Expert":
        st.markdown("Depthwise conv: $y_{i}(t)=\\sum_c w_{i,c}\\,h_{\\lfloor i/D\\rfloor,c}(t)$ with max-norm ≤ 1. Patterns use $\\Sigma_f=\\mathrm{cov}(k_f * x)$ from the saved baseline pool (Haufe et al. 2014).")


def _eeg_journey(ctx):
    a, bd, ref, cn, root, sid, p, q = _eeg_common(ctx)
    slide_title("Step 3 · The journey through the network", "Follow this very recording as it is transformed, layer by layer.")
    say("The picture gets simpler at every stage, until only 4 numbers remain — one score per movement. The biggest score wins.")
    _layer_journey(a["acts"], ref["sampling_frequency_hz"], cn, a["logits"], ctx["key"])
    look("panels 1–5 show the signal after each layer (x = time, y = filters; red = high, blue = low). Panel 6 shows the 4 final scores.")


def _eeg_vote(ctx):
    a, bd, ref, cn, root, sid, p, q = _eeg_common(ctx)
    level, key = ctx["level"], ctx["key"]
    ch, pos = ref["channel_names_in_order"], ref["channel_positions_3d_m"]
    F2, nb, D = bd["F2"], bd["n_bins"], bd["D"]
    pats = analysis.eegnet_spatial_patterns(root, sid)
    peaks = analysis.temporal_peak_freqs(root, sid)
    slide_title("Step 4 · The vote", f"The last layer adds up {F2 * nb} small clues. **{_pn(cn[p])}** beat **{_pn(cn[q])}**.")
    say("Each clue is one 'feature map' at one moment in time. Red clues vote for the winner, blue clues vote for the runner-up.")
    diff = bd["contrib"][p] - bd["contrib"][q]
    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig = go.Figure(go.Heatmap(z=diff, x=[f"{i * 4 / nb:.1f}-{(i + 1) * 4 / nb:.1f}s" for i in range(nb)], y=[f"map {m + 1}" for m in range(F2)], colorscale="RdBu_r", zmid=0,
                                   hovertemplate="%{y} %{x}: %{z:.3f}<extra></extra>", colorbar=dict(thickness=10, title=dict(text="vote strength", side="right"))))
        fig.update_yaxes(autorange="reversed")
        _axis(fig, "Moment in the recording (seconds)", "Feature map (a learned clue)")
        plot(viz._layout(fig, f"Clues for '{_pn(cn[p])}' (red) vs '{_pn(cn[q])}' (blue)", 430), key=f"{key}_eeg_heat")
    with c2:
        plot(viz.contrib_bar([f"map {m + 1}" for m in range(F2)], diff.sum(1), "Total vote of each feature map", topn=10, height=430, ytitle="Feature map"), key=f"{key}_eeg_maps")
    look("left: every square is one clue at one moment. Right: all moments added up for each feature map.")
    if level != "Beginner":
        st.latex(r"z_c=\sum_{j=1}^{256}W_{c,j}\,h_j+b_c,\qquad P(c)=\mathrm{softmax}(z)_c")
        st.caption(f"Sum of all {F2 * nb} terms + bias = class score. Recomputed by hand vs the saved model: max error {bd['max_err_vs_model']:.1e}.")
        m_star = int(np.argmax(np.abs(diff.sum(1))))
        w_in = bd["pointwise"][m_star]
        top_in = np.argsort(-np.abs(w_in))[:3]
        st.markdown(f"##### The most decisive clue: feature map {m_star + 1}")
        cols = st.columns(3)
        for col, i in zip(cols, top_in):
            with col:
                plot(viz.topomap(pats[i], ch, pos, f"scalp listener #{i + 1} · weight {w_in[i]:+.2f}", show_names=False, height=270), key=f"{key}_chain_{i}")
                st.caption(f"works with ≈ **{peaks[i // D]:.0f} Hz** waves")


# ----------------------------------------------------------------------------- what it looked at
def attribution_section(ctx):
    a, ref, level, key = ctx["a"], ctx["ref"], ctx["level"], ctx["key"]
    cn = ctx["class_names"]
    e = a["expl"]
    ch, pos, fs = ref["channel_names_in_order"], ref["channel_positions_3d_m"], ref["sampling_frequency_hz"]
    T = e["time_importance"].size
    tgt = _pn(cn[a["target"]])
    slide_title("What did the computer look at?", f"We asked: which parts of the recording pushed the computer toward “{tgt}”?")
    say("Think of a highlighter pen: **red** marks the parts that supported the answer, **blue** marks the parts that argued against it.")
    top = signals.top_channels(e["channel_importance"], ch, 4)
    st.markdown(f"**Most important electrodes:** {', '.join(top)}  ·  **Most important rhythm:** {signals_band(e)}")
    t1, t2, t3, t4 = st.tabs(["Where on the head?", "When?", "Which rhythm?", "When + which rhythm"])
    with t1:
        plot(viz.topomap(e["channel_signed"], ch, pos, "Where on the head the evidence came from", height=400, colorbar_title="◀ against | for ▶"), key=f"{key}_attr_topo")
        look("the head seen from above (nose at top). Red patches supported the answer, blue patches argued against it.")
    with t2:
        plot(viz.time_curves({"importance": e["time_importance"]}, fs, T, "When did the evidence arrive?", smooth=16, vspan=(1.0, 4.0), ytitle="How much that moment mattered",
                             colors={"importance": store.MODEL_COLORS[a["model"]]}), key=f"{key}_attr_time")
        look("x-axis = seconds after the cue, y-axis = how much that moment mattered. Green zone = when people usually imagine the movement.")
    with t3:
        plot(viz.bars(signals.BAND_NAMES, e["freq_importance"], "Which brain rhythm mattered?", signed=True, color=store.MODEL_COLORS[a["model"]],
                      ytitle="Score drop if this rhythm is removed", xtitle="Brain rhythm (band)"), key=f"{key}_attr_band")
        look("we removed one rhythm at a time. A tall green bar = the answer got much weaker without it = that rhythm is important.")
    with t4:
        plot(viz.tf_heat(e["tf_importance"], signals.BAND_NAMES, fs, T, "Rhythm × moment importance"), key=f"{key}_attr_tf")
        look("x = time, y = rhythm. Bright squares = that rhythm at that moment was important.")
        if level != "Beginner":
            with st.expander("Electrode × time map (every sensor at every moment)"):
                plot(viz.heat_signal(e["ig"], ch, fs, "Evidence per electrode and moment", height=430, cbar="evidence"), key=f"{key}_attr_map")
    if level == "Expert":
        st.markdown("$\\mathrm{IG}_i(x)=(x_i-x'_i)\\int_0^1\\partial_i F(x'+\\alpha(x-x'))d\\alpha$ with 3 baselines $x'$ from training trials, 32 Riemann steps; completeness error "
                    f"{abs(float(e['ig_completeness_delta'])):.2e}. Band/TF maps: Δ target-logit when the band is subtracted via zero-phase Butterworth band-pass.")


def signals_band(e):
    i = int(np.argmax(np.abs(e["freq_importance"])))
    lo, hi = list(signals.FREQ_BANDS.values())[i]
    return f"{signals.BAND_NAMES[i].replace('_', ' ')} ({lo}–{hi} Hz)"


# ----------------------------------------------------------------------------- sanity & caveats
def sanity_section(ctx):
    a, ref, level, key = ctx["a"], ctx["ref"], ctx["level"], ctx["key"]
    cn = ctx["class_names"]
    ch = ref["channel_names_in_order"]
    tgt = cn[a["target"]]
    imp = a["expl"]["channel_importance"]
    li = signals.lateralization_index(imp, ch)
    mid = float(sum(imp[ch.index(c)] for c in signals.MIDLINE_CH if c in ch))
    slide_title("Does it make sense?", "Scientists know where in the brain each movement shows up. Did the computer look in the right place?")
    st.markdown(f"For **{_pn(tgt)}**, scientists expect: {CLASS_HINT[tgt]}")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        plot(viz.gauge(li, "Left or right side of the head?", axis_label="−1 = left side · 0 = middle · +1 = right side"), key=f"{key}_lat")
    with c2:
        if tgt == "left_hand":
            ok = li > 0.1
            txt = f"The evidence leans **{'right' if li > 0 else 'left'}** (index {li:+.2f}). " + ("Matches what scientists expect." if ok else "Not clearly on the expected side — be careful with this answer.")
        elif tgt == "right_hand":
            ok = li < -0.1
            txt = f"The evidence leans **{'left' if li < 0 else 'right'}** (index {li:+.2f}). " + ("Matches what scientists expect." if ok else "Not clearly on the expected side — be careful with this answer.")
        else:
            ok = abs(li) < 0.35 or mid > 0.2
            txt = f"The middle of the head carries **{mid:.0%}** of the evidence (side index {li:+.2f}). " + ("Plausible for this movement." if ok else "Strongly one-sided evidence is unusual here.")
        callout("ok" if ok else "warn", "Yes, it makes sense" if ok else "Hmm, not sure", txt)
        st.caption("This only checks the obvious. A model can be right for the wrong reason (for example, eye or muscle noise).")


def caveats_section(ctx):
    a, root, sid, key = ctx["a"], ctx["root"], ctx["sid"], ctx["key"]
    conf, _ = confidence_label(a["probs"])
    edited = ctx.get("edited", False)
    e = a["expl"]
    slide_title("Can I trust this answer?", "A quick health-check — like a car's dashboard lights.")
    m = store.get_metrics(root, sid)[f"{a['model']}_test"]
    ld = float(np.abs(e["ig_completeness_delta"]))
    kpi_row([("How sure it is", {"high": "High ", "moderate": "Medium ", "low": "Low "}[conf], f"top choice {a['probs'].max():.0%}"),
             ("How often it is right (this person)", f"{m['accuracy']:.0%}", "guessing at random would be 25%"),
             ("Did you change the signal?", "yes " if edited else "no ", "changed signals are unfamiliar to the model")])
    bs = store.get_baseline_stats(root, sid)
    msgs = []
    if m["accuracy"] < 0.5:
        msgs.append("This person's model is weak overall (under 50% right), so single answers are unreliable.")
    if conf == "low":
        msgs.append("The computer is unsure: its top two choices are close.")
    if edited:
        msgs.append("You changed or invented this signal; the model never trained on signals like it.")
    if bs and "channel_std_uV" in bs:
        r = float(np.std(ctx["x"], axis=1).mean() / (bs["channel_std_uV"].mean() or 1))
        if not (0.4 < r < 2.5):
            msgs.append(f"The signal is {r:.1f}× stronger/weaker than usual — check the units.")
    if msgs:
        callout("warn", "Things to keep in mind", "<ul>" + "".join(f"<li>{t}</li>" for t in msgs) + "</ul>")
    else:
        callout("ok", "No warning lights", "Confident answer, normal-looking signal, and the explanation adds up.")
    if level_is_technical(ctx):
        st.caption(f"Explanation completeness error: {ld:.1e} (≈ 0 means the explanation adds up to the model score) · κ = {m['kappa']:.2f}")


def level_is_technical(ctx):
    return ctx["level"] != "Beginner"


# ----------------------------------------------------------------------------- the signal & the recipe
def _signal_slide(ctx):
    ref, level, key = ctx["ref"], ctx["level"], ctx["key"]
    ch, fs = ref["channel_names_in_order"], ref["sampling_frequency_hz"]
    slide_title("The brain signal", "22 sensors on the head recorded 4 seconds of tiny electrical wiggles.")
    say(lv(level, "When you *imagine* moving a hand, the brain's rhythms change a little. The computer looks for that change.",
           "Motor imagery changes power in the **mu (8–13 Hz)** and **beta (13–30 Hz)** bands (ERD/ERS).",
           f"Input tensor X ∈ ℝ^(22×{ctx['x'].shape[1]}), µV, band-pass 4–38 Hz (zero-phase IIR), fs = {fs:g} Hz; no artifact rejection."))
    t1, t2 = st.tabs(["The wiggles (time)", "The speeds (frequency)"])
    with t1:
        plot(viz.signal_figure(ctx["x"], ch, fs, height=430), key=f"{key}_sig")
        look("each line is one electrode. Left→right = time after the cue. Up/down = voltage. Bigger wiggles = stronger signal.")
    with t2:
        plot(viz.spectrum_figure([("this recording", ctx["x"])], fs, bands=signals.FREQ_BANDS), key=f"{key}_spec")
        look("x = how fast the waves go (Hz), y = how strong they are (log scale). Coloured zones = brain-rhythm bands.")


def _recipe_slide(ctx):
    a, level = ctx["a"], ctx["level"]
    slide_title(f"How {store.MODEL_SHORT[a['model']]} thinks", "A recipe with a few simple steps.")
    if a["model"] == "eegnet":
        arch_flow([("Signal", "22 × 513"), ("Rhythm filters", "which speed?"), ("Scalp filters", "which area?"), ("Shrink", "÷4"), ("Combine", "16 clues"), ("Shrink", "÷8"), ("Vote", "4 movements"), ("Answer", "probabilities")])
        say(lv(level, "**EEGNet** is a small artificial brain. It learns *by itself* which rhythms and head areas are useful, just by seeing many examples.",
               "EEGNet-v4 (Lawhern et al., 2018): temporal conv → depth-wise spatial conv → separable conv → dense layer; filters are learned end-to-end.",
               "F1=8, D=2, F2=16, kernels 64/16; BN+ELU+avg-pool(4,8)+dropout 0.5; max-norm 1 (spatial), 0.25 (dense); Adam, early stopping."))
    else:
        arch_flow([("Signal", "22 × 513"), ("Virtual mics", "8 listeners"), ("Loudness", "8 numbers"), ("Vote", "weighted sum"), ("Answer", "probabilities")])
        say(lv(level, "**CSP + LDA** is the classic recipe: first find head patterns whose *loudness* differs between movements, then take one simple weighted vote.",
               "Common Spatial Patterns learn spatial filters maximising class differences in variance; log-variance is the feature; LDA classifies the 8-D vector.",
               "Features $f_k=\\log\\mathrm{var}(\\mathbf w_k^\\top \\mathbf x)$; LDA with Ledoit–Wolf shrinkage: $z_c=\\mathbf a_c^\\top\\mathbf f+b_c$. Linear after the log → exact explanation."))


# ----------------------------------------------------------------------------- the whole story, one slide at a time
def story_steps(ctx):
    """List of (label, render_fn) – reused by the Playground (flattened) and Compare (nested).
    Labels only depend on ctx['model'] and ctx['level'] so they can be listed before the model has run."""
    level = ctx["level"]
    model = ctx.get("model") or ctx["a"]["model"]
    steps = [("Answer", lambda: prediction_card(ctx["a"], ctx["class_names"], ctx.get("true_label"), ctx["key"])),
             ("The signal", lambda: _signal_slide(ctx))]
    if level != "Beginner":
        steps.append(("The recipe", lambda: _recipe_slide(ctx)))
        if model == "csp_lda":
            steps += [("Listeners", lambda: _csp_filters(ctx)), ("Loudness", lambda: _csp_power(ctx)), ("The vote", lambda: _csp_vote(ctx))]
        else:
            steps += [("Rhythms", lambda: _eeg_rhythm(ctx)), ("Head spots", lambda: _eeg_scalp(ctx)), ("Journey", lambda: _eeg_journey(ctx)), ("The vote", lambda: _eeg_vote(ctx))]
    steps += [("What it saw", lambda: attribution_section(ctx)), ("Makes sense?", lambda: sanity_section(ctx)), ("Trust it?", lambda: caveats_section(ctx))]
    return steps


def render_story(ctx):
    """ctx: root, sid, model, x, a (analysis), ref, class_names, true_label, level, key, edited"""
    if ctx["level"] == "Beginner":
        st.caption("Want to peek inside the model too? Open Settings (top right) and choose **Intermediate** detail.")
    pager(f"{ctx['key']}_story", story_steps(ctx))