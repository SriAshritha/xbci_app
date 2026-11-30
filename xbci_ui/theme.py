"""Look & feel: a calm, Google-like interface.

Design principles used here (HCI):
  * one idea per screen  (step-by-step "slides" instead of long scrolling pages)
  * progressive disclosure (details hidden until asked for)
  * recognition over recall (icons + plain-language labels, always-visible progress)
  * immediate feedback (live sliders, instant results, friendly messages)
  * generous white-space, one accent colour, large readable text
"""
import html

import streamlit as st

PRIMARY = "#1a73e8"      # Google blue
INK = "#202124"
MUTED = "#5f6368"
LINE = "#dadce0"
BG = "#ffffff"
SOFT = "#f8f9fa"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=Google+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Google Sans','Roboto','Inter','Segoe UI',system-ui,sans-serif; color:{INK}; font-size:17px; }}
.stApp {{ background:{BG}; }}
header[data-testid="stHeader"] {{ background:transparent; height:0; }}
#MainMenu, footer {{ visibility:hidden; }}
section[data-testid="stSidebar"] {{ display:none; }}
.block-container {{ padding-top:.8rem; padding-bottom:4rem; max-width:1100px; }}
h1,h2,h3,h4 {{ color:{INK}; font-weight:500; letter-spacing:0; }}

/* ---------- top bar ---------- */
.xb-brand {{ display:flex; align-items:center; gap:.6rem; }}
.xb-logo {{ width:36px; height:36px; border-radius:50%; background:conic-gradient(#ea4335,#fbbc04,#34a853,#1a73e8,#ea4335);
  display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700; }}
.xb-logo i {{ width:26px; height:26px; border-radius:50%; background:#fff; color:{PRIMARY}; font-style:normal; display:flex; align-items:center; justify-content:center; font-size:.95rem; }}
.xb-brand b {{ font-size:1.15rem; font-weight:500; }}
.xb-brand span {{ display:block; font-size:.78rem; color:{MUTED}; }}
.xb-chip {{ display:inline-block; padding:.2rem .7rem; border-radius:999px; font-size:.78rem; font-weight:500; background:{SOFT}; border:1px solid {LINE}; color:{MUTED}; max-width:100%; word-break:break-all; }}
.xb-chip.ok {{ background:#e6f4ea; border-color:#ceead6; color:#137333; }}
.xb-chip.blue {{ background:#e8f0fe; border-color:#d2e3fc; color:#1967d2; }}
.xb-chip.gray {{ background:{SOFT}; }}

/* navigation pills */
.st-key-nav div[role="radiogroup"] {{ gap:.2rem; flex-wrap:wrap; justify-content:center; }}
.st-key-nav label {{ padding:.4rem .95rem; border-radius:999px; cursor:pointer; margin:0; border:1px solid transparent; }}
.st-key-nav label > div:first-child {{ display:none; }}
.st-key-nav label p {{ font-size:.95rem; font-weight:500; color:{MUTED}; margin:0; }}
.st-key-nav label:has(input:checked) {{ background:#e8f0fe; }}
.st-key-nav label:has(input:checked) p {{ color:{PRIMARY}; }}
.st-key-nav label:hover {{ background:{SOFT}; }}

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:#fff; border-radius:16px; border-color:{LINE}; }}
.xb-card {{ background:#fff; border:1px solid {LINE}; border-radius:16px; padding:1.1rem 1.3rem; margin-bottom:.8rem; }}
.xb-card h4 {{ margin:0 0 .35rem 0; }}
.xb-hero {{ text-align:center; padding:1.6rem 1rem 1rem 1rem; }}
.xb-hero h1 {{ font-size:2.3rem; margin:0 0 .5rem 0; font-weight:500; }}
.xb-hero p {{ color:{MUTED}; font-size:1.12rem; margin:0 auto; max-width:760px; }}
.xb-kpi {{ background:{SOFT}; border-radius:16px; padding:.9rem 1.1rem; overflow:hidden; height:100%; }}
.xb-kpi .v {{ font-size:1.8rem; font-weight:500; line-height:1.15; color:{PRIMARY}; }}
.xb-kpi .v.long {{ font-size:1.05rem; word-break:break-all; }}
.xb-kpi .l {{ font-size:.85rem; color:{MUTED}; font-weight:500; }}
.xb-kpi .s {{ font-size:.8rem; color:{MUTED}; }}

/* big answer */
.xb-answer {{ text-align:center; background:{SOFT}; border-radius:20px; padding:1.6rem 1rem; margin:.4rem 0 1rem 0; }}
.xb-answer .e {{ font-size:3.2rem; line-height:1.1; }}
.xb-answer .t {{ font-size:2.2rem; font-weight:500; }}
.xb-answer .s {{ color:{MUTED}; font-size:1.05rem; margin-top:.3rem; }}

/* slide header */
.xb-slide {{ margin:.2rem 0 .8rem 0; }}
.xb-slide .t {{ font-size:1.7rem; font-weight:500; line-height:1.25; }}
.xb-slide .d {{ color:{MUTED}; font-size:1.05rem; margin-top:.25rem; }}
.xb-step {{ display:flex; gap:.85rem; align-items:flex-start; margin:.4rem 0 .6rem 0; }}
.xb-step .n {{ min-width:32px; height:32px; border-radius:50%; background:{PRIMARY}; color:#fff; font-weight:500; display:flex; align-items:center; justify-content:center; }}
.xb-step .t {{ font-size:1.2rem; font-weight:500; }}
.xb-step .d {{ color:{MUTED}; font-size:.95rem; }}

/* progress */
.xb-prog {{ height:6px; background:#e8eaed; border-radius:99px; overflow:hidden; margin:.2rem 0 .6rem 0; }}
.xb-prog > div {{ height:100%; background:{PRIMARY}; border-radius:99px; transition:width .4s ease; }}
.xb-foot {{ text-align:center; color:{MUTED}; font-size:.9rem; padding-top:.5rem; }}

/* stepper (radio with key ending in __nav) */
div[class*="__nav"] div[role="radiogroup"] {{ gap:.25rem; flex-wrap:wrap; justify-content:center; }}
div[class*="__nav"] label {{ padding:.3rem .8rem; border-radius:999px; border:1px solid {LINE}; cursor:pointer; margin:0; background:#fff; }}
div[class*="__nav"] label > div:first-child {{ display:none; }}
div[class*="__nav"] label p {{ font-size:.88rem; font-weight:500; color:{MUTED}; margin:0; }}
div[class*="__nav"] label:has(input:checked) {{ background:{PRIMARY}; border-color:{PRIMARY}; }}
div[class*="__nav"] label:has(input:checked) p {{ color:#fff; }}
div[class*="__nav"] label:hover {{ background:#e8f0fe; }}

/* callouts */
.xb-call {{ border-radius:14px; padding:.8rem 1rem; margin:.6rem 0; font-size:.98rem; border:1px solid; }}
.xb-call.tip {{ background:#e8f0fe; border-color:#d2e3fc; }}
.xb-call.warn {{ background:#fef7e0; border-color:#feefc3; }}
.xb-call.ok {{ background:#e6f4ea; border-color:#ceead6; }}
.xb-call.bad {{ background:#fce8e6; border-color:#fad2cf; }}
.xb-call b.h {{ display:block; margin-bottom:.15rem; }}
.xb-say {{ background:{SOFT}; border-left:4px solid {PRIMARY}; border-radius:10px; padding:.7rem 1rem; margin:.5rem 0; font-size:1.05rem; }}
.xb-look {{ color:{MUTED}; font-size:.92rem; margin:.1rem 0 .8rem 0; }}
.xb-verdict {{ border-radius:16px; padding:1rem 1.3rem; font-size:1.15rem; font-weight:500; margin:.3rem 0 .8rem 0; }}
.xb-verdict.agree {{ background:#e6f4ea; color:#137333; }}
.xb-verdict.disagree {{ background:#fef7e0; color:#b06000; }}

/* model-flow */
.xb-arch {{ display:flex; flex-wrap:wrap; gap:.4rem; align-items:center; }}
.xb-block {{ background:#fff; border:1px solid {LINE}; border-left:4px solid {PRIMARY}; border-radius:10px; padding:.4rem .7rem; font-size:.85rem; }}
.xb-block small {{ color:{MUTED}; display:block; }}
.xb-arrow {{ color:#9aa0a6; font-size:1.1rem; }}

.stButton>button {{ border-radius:999px; font-weight:500; padding:.45rem 1.3rem; border:1px solid {LINE}; }}
.stButton>button[kind="primary"] {{ background:{PRIMARY}; border:none; color:#fff; }}
.stButton>button[kind="primary"]:hover {{ background:#1765cc; }}
div[data-testid="stFileUploaderDropzone"] {{ border:2px dashed {LINE}; border-radius:16px; background:{SOFT}; }}
.stTabs [data-baseweb="tab"] {{ font-weight:500; }}
.small-muted {{ color:{MUTED}; font-size:.85rem; }}
@media (max-width: 700px) {{ html, body, .stApp {{ font-size:16px; }} .xb-hero h1 {{ font-size:1.7rem; }} }}
</style>
"""

# keys that must never be re-assigned (buttons / uploaders / editors cannot be set through session_state)
_NO_KEEP_SUFFIX = ("_run", "_rnd", "_play", "_file", "_dl", "_ex", "_tf_ed", "_btn", "_go", "_again", "_back", "_next", "_ask", "_reset", "verify")


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def keep_state(prefixes):
    """Streamlit forgets the value of a widget that is not drawn in a run. Because every page here is a
    step-by-step 'slide show', we re-assign the values of the input widgets on each run so that going to
    another slide and back never resets what the person chose."""
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(tuple(prefixes)) and not k.endswith(_NO_KEEP_SUFFIX) and not k.endswith("__nav"):
            try:
                st.session_state[k] = st.session_state[k]
            except Exception:  # noqa
                pass


def esc(t):
    return html.escape(str(t))


def chip(text, kind=""):
    return f'<span class="xb-chip {kind}">{esc(text)}</span>'


def header():
    c1, c2, c3 = st.columns([2.0, 6.2, 1.8], vertical_alignment="center")
    with c1:
        st.markdown('<div class="xb-brand"><div class="xb-logo"><i>X</i></div><div><b>XBCI</b><span>See how a brain-computer interface thinks</span></div></div>', unsafe_allow_html=True)
    return c2, c3


def hero(title, text, chips=()):
    ch = " ".join(chips)
    st.markdown(f'<div class="xb-hero"><h1>{title}</h1><p>{text}</p><div style="margin-top:.8rem">{ch}</div></div>', unsafe_allow_html=True)


def kpi(label, value, sub=""):
    import re
    long_cls = " long" if len(re.sub(r"<[^>]+>", "", str(value))) > 11 else ""
    return f'<div class="xb-kpi"><div class="l">{esc(label)}</div><div class="v{long_cls}">{value}</div><div class="s">{sub}</div></div>'


def kpi_row(items):
    cols = st.columns(len(items))
    for c, (l, v, s) in zip(cols, items):
        c.markdown(kpi(l, v, s), unsafe_allow_html=True)


def callout(kind, title, body):
    st.markdown(f'<div class="xb-call {kind}"><b class="h">{title}</b>{body}</div>', unsafe_allow_html=True)


def say(text):
    """One-sentence plain-language takeaway (the thing a child should remember)."""
    st.markdown(f'<div class="xb-say">{text}</div>', unsafe_allow_html=True)


def look(text):
    """'What am I looking at?' caption placed directly under a chart."""
    st.markdown(f'<div class="xb-look"><b>How to read this:</b> {text}</div>', unsafe_allow_html=True)


def slide_title(title, desc=""):
    st.markdown(f'<div class="xb-slide"><div class="t">{title}</div><div class="d">{desc}</div></div>', unsafe_allow_html=True)


def step_header(n, title, desc=""):
    st.markdown(f'<div class="xb-step"><div class="n">{n}</div><div><div class="t">{title}</div><div class="d">{desc}</div></div></div>', unsafe_allow_html=True)


def big_answer(emoji, text, sub=""):
    st.markdown(f'<div class="xb-answer"><div class="e">{emoji}</div><div class="t">{text}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def arch_flow(blocks):
    parts = []
    for i, (t, s) in enumerate(blocks):
        parts.append(f'<div class="xb-block"><b>{esc(t)}</b><small>{esc(s)}</small></div>')
        if i < len(blocks) - 1:
            parts.append('<div class="xb-arrow">➜</div>')
    st.markdown('<div class="xb-arch">' + "".join(parts) + "</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- the "slide show"
def goto(key, label):
    st.session_state[f"{key}__nav"] = label


def _step(key, delta, labels):
    cur = st.session_state.get(f"{key}__nav", labels[0])
    i = labels.index(cur) if cur in labels else 0
    st.session_state[f"{key}__nav"] = labels[max(0, min(len(labels) - 1, i + delta))]


def pager(key, steps, unlocked=None, locked_msg="Please finish the earlier step first.", show_footer=True):
    """Show ONE step at a time with a progress bar, clickable step chips and Back / Next buttons.

    steps: list of (label, render_fn).  unlocked: index of the last step the person may open (None = all).
    """
    labels = [s[0] for s in steps]
    nk = f"{key}__nav"
    if st.session_state.get(nk) not in labels:
        st.session_state[nk] = labels[0]
    i = labels.index(st.session_state[nk])
    n = len(labels)
    max_ok = n - 1 if unlocked is None else unlocked
    pct = int(100 * (i + 1) / n)
    st.markdown(f'<div class="xb-prog"><div style="width:{pct}%"></div></div>', unsafe_allow_html=True)
    st.radio("Steps", labels, horizontal=True, key=nk, label_visibility="collapsed")
    i = labels.index(st.session_state[nk])
    if i > max_ok:
        callout("warn", "One step at a time ", locked_msg)
        st.button(f"Go to “{labels[max_ok]}”", key=f"{key}_go", on_click=goto, args=(key, labels[max_ok]))
        return i
    steps[i][1]()
    if show_footer:
        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
        b1, mid, b3 = st.columns([1, 2, 1], vertical_alignment="center")
        with b1:
            st.button("◀  Back", key=f"{key}_back", on_click=_step, args=(key, -1, labels), disabled=i == 0, use_container_width=True)
        with mid:
            st.markdown(f'<div class="xb-foot">Step {i + 1} of {n}</div>', unsafe_allow_html=True)
        with b3:
            st.button("Next  ▶", key=f"{key}_next", type="primary", on_click=_step, args=(key, 1, labels), disabled=(i >= n - 1 or i + 1 > max_ok), use_container_width=True)
    return i


# ----------------------------------------------------------------------------- version-safe widgets
def plot(fig, key=None):
    cfg = {"displaylogo": False, "toImageButtonOptions": {"scale": 2}, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    try:
        from . import viz
        viz.ensure_axis_titles(fig)
    except Exception:  # noqa
        pass
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config=cfg)


def table(df, hide_index=True):
    try:
        st.dataframe(df, width="stretch", hide_index=hide_index)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=hide_index)