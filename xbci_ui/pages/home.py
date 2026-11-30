"""Start here: what is a BCI? A guided, animated tour from brain signal to decision."""
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .. import analysis, signals, store, viz
from ..theme import callout, chip, goto, hero, kpi_row, look, pager, plot, say, slide_title

TOUR = [
    ("1 · Record", "22 sensors on the head record 4 seconds of tiny brain voltages, starting at the cue."),
    ("2 · Listen", "Smart mixes of the sensors ('virtual microphones') each listen to one pattern on the head."),
    ("3 · Measure", "Each microphone is squeezed into ONE number: how loud its rhythm was. Diamonds = this recording, bars = typical values."),
    ("4 · Vote", "Every number is multiplied by a weight. The bars show which numbers made the winner beat the runner-up."),
    ("5 · Decide", "The scores become probabilities. The tallest bar is the computer's answer."),
]
TOUR_LABELS = [t[0] for t in TOUR]


# ----------------------------------------------------------------------------- slide 1
def _s_what(S):
    root = S["root"]
    slide_title("What is a brain–computer interface? → ", "A way for a computer to understand what you are thinking — without you moving at all.")
    cols = st.columns(5)
    items = [("", "Imagine", "A person imagines moving a hand, both feet or the tongue."), ("", "Record", "22 sensors on the head measure tiny brain signals."),
             ("", "Clean", "We keep the useful wave speeds and cut a 4-second window."), ("", "Decode", "A computer turns the window into one of 4 commands."),
             ("", "Explain", "<b>This app:</b> why did the computer decide that?")]
    for c, (ic, t, tx) in zip(cols, items):
        c.markdown(f'<div class="xb-card" style="min-height:170px;text-align:center"><div style="font-size:2rem">{ic}</div><b>{t}</b><div class="small-muted" style="margin-top:.3rem">{tx}</div></div>', unsafe_allow_html=True)
    acc = store.accuracy_table(root)
    n_sub = len(store.list_subjects(root))
    kpi_row([("People", str(n_sub), "each has their own models"),
             ("EEGNet is right", f"{acc['EEGNet test'].mean():.0%}" if len(acc) else "–", "on average · guessing = 25%"),
             ("CSP+LDA is right", f"{acc['CSP+LDA test'].mean():.0%}" if len(acc) else "–", "on average · guessing = 25%"),
             ("Movements", "4", "left hand · right hand · feet · tongue")])
    say("New here? Press **Next ▶** and take the 1-minute tour. Everything in this app works the same way: one small step at a time.")


# ----------------------------------------------------------------------------- slide 2 : the tour
def _s_tour(S):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    ch, pos, fs = ref["channel_names_in_order"], ref["channel_positions_3d_m"], ref["sampling_frequency_hz"]
    slide_title("A 1-minute tour ", "Watch one real recording travel from brain signal to answer. Press play, or drag the slider.")
    d = store.get_subject_data(root, sid)
    te = store.get_split(root, sid)["test_idx"]
    c1, c2 = st.columns([1, 2])
    with c1:
        cls = st.radio("Which movement was imagined?", list(cn), index=1, key="tour_cls", format_func=lambda c: f"{viz.CLASS_EMOJI.get(c, '')} {viz.CLASS_PLAIN.get(c, c).capitalize()}")
    idx = te[d["y"][te] == cn.index(cls)]
    x = d["X"][int(idx[0])].astype(np.float32)
    lg, pr = analysis.quick_predict(root, "csp_lda", sid, x)
    bd = analysis.csp_breakdown(root, sid, x, lg)
    stats = analysis.csp_class_feature_stats(root, sid)
    p, q = int(pr.argmax()), int(np.argsort(-pr)[1])
    with c2:
        step = st.select_slider("Tour step", options=TOUR_LABELS, key="tour_step")
    play = st.button("▶ Play the whole tour", key="tour_play")
    box = st.empty()

    def draw(i, tag):
        with box.container(border=True):
            st.markdown(f"**{TOUR[i][0]}** — {TOUR[i][1]}")
            if i == 0:
                plot(viz.signal_figure(x, ch, fs, f"Brain signal (the person imagined: {viz.CLASS_PLAIN[cls]})", height=380), key=f"tour_{tag}_0")
                look("each line is one sensor; left→right = time after the cue.")
            elif i == 1:
                a, b = st.columns([1.2, 1])
                with a:
                    plot(viz.heat_signal(bd["virtual_channels"], [f"Mic {k + 1}" for k in range(8)], fs, "What the 8 virtual microphones heard", height=300, y_title="Virtual microphone", cbar="loudness (µV)"), key=f"tour_{tag}_1a")
                with b:
                    top = np.argsort(-np.abs(bd["contrib"][p] - bd["contrib"][q]))[:2]
                    plot(viz.topomap_grid([bd["patterns"][k] for k in top], [f"Mic {k + 1}: where it listens" for k in top], ch, pos, ncols=2, height_per_row=250), key=f"tour_{tag}_1b")
            elif i == 2:
                fig = go.Figure()
                for c in range(4):
                    fig.add_trace(go.Bar(x=[f"Mic {k + 1}" for k in range(8)], y=stats["mean"][c], name=viz.CLASS_PLAIN[cn[c]], marker_color=viz.CLASS_COLORS[cn[c]], opacity=0.5))
                fig.add_trace(go.Scatter(x=[f"Mic {k + 1}" for k in range(8)], y=bd["features"], mode="markers", name="this recording", marker=dict(symbol="diamond", size=14, color="black")))
                fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.15))
                fig.update_xaxes(title="Virtual microphone")
                fig.update_yaxes(title="Loudness (log band power)")
                plot(viz._layout(fig, "How loud was each microphone?", 340), key=f"tour_{tag}_2")
                look("diamonds = this recording; coloured bars = what each movement usually looks like.")
            elif i == 3:
                diff = bd["contrib"][p] - bd["contrib"][q]
                plot(viz.contrib_bar([f"Mic {k + 1}" for k in range(8)], diff, f"What made '{viz.CLASS_PLAIN[cn[p]]}' beat '{viz.CLASS_PLAIN[cn[q]]}'", topn=8, ytitle="Clue (virtual microphone)"), key=f"tour_{tag}_3")
                look("green bars voted for the winner, red bars for the runner-up.")
            else:
                plot(viz.prob_bar(pr, cn, cn[p], cn[d["y"][int(idx[0])]], color=viz.BLUE, title="The computer's answer"), key=f"tour_{tag}_4")
                look("the tallest bar is the answer; true marks what the person really imagined.")

    if play:
        for i in range(len(TOUR)):
            draw(i, f"p{i}")
            time.sleep(1.8)
    else:
        draw(TOUR_LABELS.index(step), "s")


# ----------------------------------------------------------------------------- slide 3 : ERD
def _s_brain(S):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    ch, pos, fs = ref["channel_names_in_order"], ref["channel_positions_3d_m"], ref["sampling_frequency_hz"]
    slide_title("What does the brain actually do? ", "Imagining a movement quietens the brain's rhythm on the opposite side of the head.")
    band = st.radio("Brain rhythm to look at", ["mu (8–13 Hz)", "beta (13–30 Hz)"], horizontal=True, key="erd_band")
    b = (8.0, 13.0) if band.startswith("mu") else (13.0, 30.0)
    r = analysis.band_power_contrast(root, sid, b, (1.5, 3.5))
    T = r["curves"].shape[2]
    t1, t2 = st.tabs(["Over time", "On the head"])
    with t1:
        curves = {}
        for cname in ["left_hand", "right_hand"]:
            for e in ["C3", "C4"]:
                curves[f"{viz.CLASS_PLAIN[cname]} · sensor {e} ({'left' if e == 'C3' else 'right'} side)"] = r["curves"][cn.index(cname), ch.index(e)]
        fig = viz.time_curves(curves, fs, T, f"{band.split()[0]} rhythm strength compared with average", ytitle="Rhythm strength (dB; below 0 = quieter than average)", smooth=1, vspan=(1.0, 4.0), height=380)
        for nm, kw in [("left hand · sensor C3 (left side)", dict(color=viz.BLUE, dash="dot")), ("left hand · sensor C4 (right side)", dict(color=viz.BLUE)),
                       ("right hand · sensor C3 (left side)", dict(color=viz.RED)), ("right hand · sensor C4 (right side)", dict(color=viz.RED, dash="dot"))]:
            fig.update_traces(selector=dict(name=nm), line=kw)
        plot(fig, key="erd_curves")
        look("x = seconds after the cue; y = how strong the rhythm is (below 0 = quieter than usual). Solid lines should dip: left hand → right side, right hand → left side.")
    with t2:
        plot(viz.topomap_grid(list(r["maps"]), [viz.CLASS_PLAIN[c].capitalize() for c in cn], ch, pos, ncols=2, share_scale=True, height_per_row=250), key="erd_maps")
        look("heads seen from above (nose at top). <b>Blue</b> = quieter than average (the 'dip'), red = louder. Window: 1.5–3.5 s.")
    callout("tip", "Real brains are messy", "Not everybody shows a clean dip — some people show almost none, which is one reason their computer-brain is less accurate.")


# ----------------------------------------------------------------------------- slide 4 : what can you do
def _s_next(S):
    slide_title("Where to go next ", "Pick what sounds fun — you can always come back.")
    cards = [("Try it", "Pick a brain signal, **guess** what was imagined, and see how the computer decides.", "Try it"),
             ("Compare", "Give the same signal to two different computer-brains. Do they agree?", "Compare"),
             ("Inside", "Open the models and look at the real numbers they learned.", "Inside"),
             ("Scores", "How often is each computer-brain right? Can you trust its confidence?", "Scores"),
             ("Questions", "Scientific questions answered from the data.", "Questions"),
             ("Learn", "Short articles, videos and a glossary.", "Learn")]
    for i in range(0, 6, 3):
        cs = st.columns(3)
        for c, (t, tx, tgt) in zip(cs, cards[i:i + 3]):
            with c:
                st.markdown(f'<div class="xb-card" style="min-height:130px"><h4>{t}</h4><div class="small-muted">{tx}</div></div>', unsafe_allow_html=True)
                st.button(f"Open {t}", key=f"home_open_{i}_{t}", on_click=lambda g=tgt: st.session_state.update({"nav": g}), use_container_width=True)
    callout("tip", "Make it easier or deeper", "Open <b>Settings</b> (top right). <b>Beginner</b> = simple words and fewer details; <b>Intermediate</b> / <b>Expert</b> add the technical parts and equations.")


def render(S):
    hero("See <span style='color:#1a73e8'>why</span> a computer reads your mind ",
         "Two computer-brains look at the same brain signals and decide what movement a person imagined. This app lets you watch them think — one small step at a time.",
         [chip("no experience needed", "blue"), chip("4 movements", "gray"), chip("real brain recordings", "gray")])
    pager("home", [("Welcome", lambda: _s_what(S)), ("1-minute tour", lambda: _s_tour(S)), ("The brain", lambda: _s_brain(S)), ("What next", lambda: _s_next(S))])