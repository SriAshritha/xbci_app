"""Try it (Playground): give ONE model a brain signal and follow, slide by slide, WHY it answered what it did."""
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from .. import analysis, explain_ui, inputs_ui, store, viz
from ..theme import callout, chip, goto, hero, look, pager, plot, say, slide_title, table, big_answer

CHOOSE, GUESS = "1. Pick a signal", "2. Guess & ask"


def _sig(*parts):
    h = hashlib.md5()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else str(p).encode())
    return h.hexdigest()


def _settings():
    """Read the 'advanced' options from session state (so they survive moving between slides)."""
    ss = st.session_state
    tmode = ss.get("pg_tmode", "the computer's own answer")
    tcls = ss.get("pg_tcls")
    steps = ss.get("pg_steps", 32)
    return tmode, tcls, steps


def _go_run():
    st.session_state["pg_do_run"] = True
    goto("pg", "Answer")


# ----------------------------------------------------------------------------- slide 1
def _slide_choose(S):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    slide_title("Pick a brain signal", "Choose which computer-brain you want to test, then give it a signal.")
    model = st.radio("Which computer-brain should answer?", store.MODEL_KEYS, format_func=lambda m: store.MODEL_LABELS[m], horizontal=True, key="pg_model")
    inp = inputs_ui.render_signal_builder(root, sid, ref, "pg", cn)
    if inp is None:
        st.session_state.pop("pg_inp", None)
        return
    st.session_state["pg_inp"] = inp
    if S["level"] != "Beginner":
        with st.expander("Advanced options"):
            c1, c2, c3 = st.columns(3)
            tmode = c1.selectbox("What should we explain?", ["the computer's own answer", "a movement I choose"], key="pg_tmode")
            c2.selectbox("Movement", [viz.CLASS_PLAIN[c] for c in cn], key="pg_tcls", disabled=tmode.startswith("the"))
            c3.select_slider("Explanation accuracy (higher = slower)", [16, 32, 64], 32, key="pg_steps")
    say("Happy with the signal? Press **Next ▶** to make a guess and ask the computer.")


# ----------------------------------------------------------------------------- slide 2
def _slide_guess(S):
    cn = S["cn"]
    inp = st.session_state.get("pg_inp")
    slide_title("Your turn first! ", "What do you think this person was imagining? Make a guess, then ask the computer.")
    if inp is None:
        callout("warn", "No signal yet", "Go back and pick a signal first.")
        return
    opts = ["(no guess)"] + list(cn)
    st.radio("My guess:", opts, horizontal=True, key="pg_guess",
             format_func=lambda c: "I don't know" if c == "(no guess)" else f"{viz.CLASS_EMOJI.get(c, '')} {viz.CLASS_PLAIN.get(c, c).capitalize()}")
    look("hint: imagining the LEFT hand changes the rhythm over the RIGHT side of the brain, and vice-versa.")
    model = st.session_state.get("pg_model", store.MODEL_KEYS[0])
    tmode, tcls, steps = _settings()
    sig = _sig(inp["x"], model, S["sid"], tmode, tcls, steps)
    res = st.session_state.get("pg_res")
    if res and res["sig"] != sig:
        callout("warn", "You changed something", "The answers on the next slides are from your previous signal. Press the button to update them.")
    st.button("▶  Ask the computer", type="primary", key="pg_run", on_click=_go_run)
    st.caption("It takes a few seconds — the computer is also working out *why* it answered.")


def _compute(S):
    """Runs at the top of the script after the Ask button was pressed (so we can show a spinner)."""
    inp = st.session_state.get("pg_inp")
    if inp is None:
        return
    root, sid, cn = S["root"], S["sid"], S["cn"]
    model = st.session_state.get("pg_model", store.MODEL_KEYS[0])
    tmode, tcls, steps = _settings()
    target_mode = "predicted" if tmode.startswith("the") else "class"
    target_class = None if target_mode == "predicted" else [viz.CLASS_PLAIN[c] for c in cn].index(tcls or viz.CLASS_PLAIN[cn[0]])
    with st.spinner("The computer is thinking … and working out why …"):
        a = analysis.analyze(root, model, sid, inp["x"], target_mode, target_class, steps, 3)
        p0 = analysis.quick_predict(root, model, sid, inp["x_base"])[1] if inp["notes"] else None
    st.session_state["pg_res"] = dict(a=a, inp=inp, model=model, p0=p0, guess=st.session_state.get("pg_guess"), celebrated=False,
                                      sig=_sig(inp["x"], model, sid, tmode, tcls, steps))


# ----------------------------------------------------------------------------- answer slide (with the guessing game)
def _slide_answer(S, ctx):
    res = ctx["res"]
    a, inp, cn = res["a"], res["inp"], S["cn"]
    pred = cn[a["pred"]]
    g = res.get("guess")
    if g and g != "(no guess)":
        mine = viz.CLASS_PLAIN[g]
        if g == pred:
            callout("ok", "You and the computer agree!", f"You guessed <b>{mine}</b> — the same as the computer.")
            if not res["celebrated"]:
                res["celebrated"] = True
                st.balloons()
        else:
            callout("tip", "You and the computer disagree", f"You guessed <b>{mine}</b>, the computer says <b>{viz.CLASS_PLAIN[pred]}</b>. Who is right? Look at the next slides to find out why.")
    explain_ui.prediction_card(a, cn, inp["true"], "pg")
    if inp["notes"] and res["p0"] is not None:
        st.markdown("##### What did your changes do?")
        plot(viz.prob_bar(a["probs"], cn, pred, inp["true"], color=store.MODEL_COLORS[res["model"]], compare=res["p0"], compare_name="before your changes", height=300,
                          title="Answer before vs after your changes"), key="pg_effect")
        look("grey bars = the computer's belief for the ORIGINAL signal, coloured bars = after your changes.")
        if int(res["p0"].argmax()) != a["pred"]:
            callout("warn", "Your changes flipped the answer! ", f"{viz.CLASS_PLAIN[cn[int(res['p0'].argmax())]]} → <b>{viz.CLASS_PLAIN[pred]}</b> after: {', '.join(inp['notes'])}.")
    st.caption(f"Signal: {inp['desc']}")
    c1, c2 = st.columns(2)
    c1.button("Try another signal", key="pg_again", on_click=goto, args=("pg", CHOOSE), use_container_width=True)
    if S["level"] == "Beginner":
        c2.caption("Press **Next** to see *why* the computer answered this.")


def _signal_mode(S):
    ss = st.session_state
    model = ss.get("pg_model", store.MODEL_KEYS[0])
    res = ss.get("pg_res")
    ctx = dict(root=S["root"], sid=S["sid"], model=model, ref=S["ref"], class_names=S["cn"], level=S["level"], key="pg", res=res, x=None, a=None, true_label=None, edited=False)
    if res:
        ctx.update(model=res["model"], x=res["inp"]["x"], a=res["a"], true_label=res["inp"]["true"], edited=res["inp"]["edited"])
    story = explain_ui.story_steps(ctx)
    story[0] = ("Answer", lambda: _slide_answer(S, ctx))
    steps = [(CHOOSE, lambda: _slide_choose(S)), (GUESS, lambda: _slide_guess(S))] + story
    pager("pg", steps, unlocked=len(steps) - 1 if res else 1, locked_msg="Pick a signal and press “Ask the computer” first — then the answers appear here.")
    if res:
        st.markdown(f"<div style='text-align:center;margin-top:.5rem'>{chip(res['inp']['desc'], 'gray')} {chip(store.MODEL_SHORT[res['model']], 'blue')}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- feature sliders (advanced)
def _f_sliders(S):
    root, sid, ref, cn = S["root"], S["sid"], S["ref"], S["cn"]
    slide_title("Set the 8 loudness numbers", "Skip the brain signal. Move the sliders yourself and watch the computer's answer change.")
    say("CSP+LDA only looks at 8 numbers (how loud each virtual microphone is). Start from a real recording, then move any slider.")
    x0, true, desc, gi = inputs_ui._dataset_trial(root, sid, "pgf", cn)
    p = store.get_csp_params(root, sid)
    W = p["filters"].astype(np.float64)
    f0 = np.log(((W @ x0.astype(np.float64)) ** 2).mean(1) + 1e-12)
    stats = analysis.csp_class_feature_stats(root, sid)
    lo = (stats["mean"] - 3 * stats["std"]).min(0)
    hi = (stats["mean"] + 3 * stats["std"]).max(0)
    cols = st.columns(4)
    f = np.zeros(8)
    for k in range(8):
        with cols[k % 4]:
            f[k] = st.slider(f"Mic {k + 1}", float(min(lo[k], f0[k]) - 0.5), float(max(hi[k], f0[k]) + 0.5), float(f0[k]), 0.01, key=f"pgf_{gi}_{k}")
    st.session_state["pgf_vals"] = dict(f=f, true=true, desc=desc)
    _f_live(S)


def _f_calc(S):
    v = st.session_state.get("pgf_vals")
    if not v:
        return None
    root, sid, cn = S["root"], S["sid"], S["cn"]
    p = store.get_csp_params(root, sid)
    coef, b = p["lda_coef"].astype(np.float64), p["lda_intercept"].astype(np.float64)
    f = v["f"]
    z = coef @ f + b
    pr = np.exp(z - z.max()); pr /= pr.sum()
    pred = int(pr.argmax()); q = int(np.argsort(-pr)[1])
    return dict(p=p, coef=coef, b=b, f=f, z=z, pr=pr, pred=pred, q=q, true=v["true"])


def _f_live(S):
    c = _f_calc(S)
    cn = S["cn"]
    plot(viz.prob_bar(c["pr"], cn, cn[c["pred"]], c["true"], color=store.MODEL_COLORS["csp_lda"], title="The computer's answer for your numbers", height=260), key="pgf_prob")
    look("move a slider above and this chart updates instantly.")


def _f_vote(S):
    c = _f_calc(S)
    if not c:
        callout("warn", "Set the numbers first", "Go back one step.")
        return
    cn = S["cn"]
    stats = analysis.csp_class_feature_stats(S["root"], S["sid"])
    diff = c["coef"][c["pred"]] * c["f"] - c["coef"][c["q"]] * c["f"]
    slide_title("Why this answer?", f"“{viz.CLASS_PLAIN[cn[c['pred']]]}” beat “{viz.CLASS_PLAIN[cn[c['q']]]}”. Here are the clues.")
    names = [f"Mic {k + 1}" for k in range(8)] + ["starting bias"]
    plot(viz.contrib_bar(names, np.append(diff, c["b"][c["pred"]] - c["b"][c["q"]]), "Which numbers decided it?", ytitle="Clue (virtual microphone)"), key="pgf_contrib")
    look("green bars voted for the winner, red bars for the runner-up. Longer bar = bigger vote.")
    fig = viz.go.Figure()
    for k in range(4):
        fig.add_trace(viz.go.Bar(x=[f"Mic {j + 1}" for j in range(8)], y=stats["mean"][k], name=viz.CLASS_PLAIN[cn[k]], marker_color=viz.CLASS_COLORS[cn[k]], opacity=0.55))
    fig.add_trace(viz.go.Scatter(x=[f"Mic {j + 1}" for j in range(8)], y=c["f"], mode="markers", name="your numbers", marker=dict(symbol="diamond", size=14, color="black")))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.15))
    fig.update_xaxes(title="Virtual microphone")
    fig.update_yaxes(title="Loudness (log band power)")
    plot(viz._layout(fig, "Your numbers (◆) vs what each movement usually looks like", 340), key="pgf_cmp")
    look("diamonds = your slider values. Coloured bars = typical values for each movement.")
    if S["level"] != "Beginner":
        st.latex(r"z_c=\sum_k a_{c,k} f_k + b_c")
        st.code("\n".join(f"z[{cn[k]:<10}] = {c['z'][k]:+8.2f}   P = {c['pr'][k]:.1%}" for k in range(4)), language="text")


def _f_head(S):
    c = _f_calc(S)
    if not c:
        callout("warn", "Set the numbers first", "Go back one step.")
        return
    ref, cn = S["ref"], S["cn"]
    ch, pos = ref["channel_names_in_order"], ref["channel_positions_3d_m"]
    diff = c["coef"][c["pred"]] * c["f"] - c["coef"][c["q"]] * c["f"]
    top = np.argsort(-np.abs(diff))[:4]
    slide_title("Where on the head?", "The 4 most important virtual microphones, drawn on a head seen from above.")
    plot(viz.topomap_grid([c["p"]["patterns"][k] for k in top], [f"Mic {k + 1} (vote {diff[k]:+.2f})" for k in top], ch, pos, ncols=4, height_per_row=240), key="pgf_topo")
    look("red/blue = which electrodes that microphone listens to. Nose is at the top.")
    say("CSP+LDA is a plain weighted vote: move one number and the score changes by exactly weight × change. EEGNet has no such hand-made numbers, so it only works with real signals.")


def _feature_mode(S):
    pager("pgf", [("1. Move the sliders", lambda: _f_sliders(S)), ("2. Why this answer?", lambda: _f_vote(S)), ("3. Where on the head?", lambda: _f_head(S))])


# ----------------------------------------------------------------------------- page
def render(S):
    if st.session_state.pop("pg_do_run", False):
        _compute(S)
    hero("Try it yourself ", "Pick a brain signal, make a guess, and see how a computer decides — and <b>why</b>.",
         [chip("one step at a time", "blue"), chip("make a guess first", "gray"), chip("see the reasons", "gray")])
    if S["level"] != "Beginner":
        mode = st.radio("Mode", ["Brain signal", "Move the numbers (advanced)"], horizontal=True, key="pg_mode", label_visibility="collapsed")
    else:
        mode = "Brain signal"
    if mode.startswith(""):
        _signal_mode(S)
    else:
        _feature_mode(S)