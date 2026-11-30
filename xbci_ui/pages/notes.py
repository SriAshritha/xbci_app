"""Learn (Notes & Blog): short articles, videos, glossary, references — one at a time."""
from pathlib import Path

import streamlit as st

from .. import content
from ..theme import callout, chip, hero, pager, slide_title

VIDEO_DIR = Path(__file__).resolve().parents[2] / "assets" / "videos"
VIDEO_TITLES = {"01_bci_pipeline": "From brain signal to decision (the BCI pipeline)",
                "02_erd_motor_imagery": "Motor imagery and ERD: why the rhythm drops",
                "03_csp_spatial_filtering": "How spatial filtering (CSP) pulls out a pattern",
                "04_explainability": "How we explain a model: occlusion and attribution"}


def _s_articles(S):
    keys = list(content.ARTICLES)
    slide_title("Short articles ", "Start with the first one and read in order — or jump to what you need.")
    sel = st.selectbox("Pick an article", keys, format_func=lambda k: f"{keys.index(k) + 1}. {content.ARTICLES[k]['title']}", key="art_sel")
    a = content.ARTICLES[sel]
    with st.container(border=True):
        st.markdown(f"## {a['title']}")
        st.markdown(f"{chip(str(a['minutes']) + ' min read', 'gray')} &nbsp; <span class='small-muted'>{a['summary']}</span>", unsafe_allow_html=True)
        st.markdown(a["body"])
    i = keys.index(sel)
    st.caption(f"Article {i + 1} of {len(keys)}" + (f" · next: {content.ARTICLES[keys[i + 1]]['title']}" if i + 1 < len(keys) else ""))


def _s_videos(S):
    slide_title("Videos ", "Watch and learn.")
    vids = sorted(VIDEO_DIR.glob("*.mp4")) if VIDEO_DIR.exists() else []
    if not vids:
        callout("tip", "No video files found", f"Drop `.mp4` files into `{VIDEO_DIR}` and they appear here automatically.")
        return
    pick = st.radio("Pick a video", vids, format_func=lambda v: VIDEO_TITLES.get(v.stem, v.stem.replace("_", " ").title()), key="vid_pick")
    st.video(str(pick))
    st.caption("Also try the interactive tour on the **Start** page and the live experiments on the **Questions** page.")


def _s_glossary(S):
    slide_title("Glossary ", "Hard words, explained.")
    q = st.text_input("Search a word", key="gl_q")
    for term, desc in content.GLOSSARY.items():
        if not q or q.lower() in term.lower() or q.lower() in desc.lower():
            st.markdown(f"**{term}** — {desc}")


def _s_refs(S):
    slide_title("Where this comes from ", "Key sources behind the methods (please check the originals before citing).")
    for r in content.REFERENCES:
        st.markdown(f"- {r}")


def render(S):
    hero("Learn ", "Plain-language articles that start from <b>what EEG is</b> and end with <b>how we explain a model</b>.",
         [chip("8 articles", "blue"), chip("videos", "gray"), chip("glossary", "gray")])
    pager("notes", [("Articles", lambda: _s_articles(S)), ("Videos", lambda: _s_videos(S)), ("Glossary", lambda: _s_glossary(S)), ("Sources", lambda: _s_refs(S))])