"""XBCI - Explainable Brain-Computer Interface (Streamlit app).  Run:  streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="XBCI · See how a BCI thinks", page_icon="", layout="wide", initial_sidebar_state="collapsed")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from xbci_ui import store, theme  # noqa: E402

theme.inject_css()

# friendly page names (the part after the emoji is what the code matches on)
PAGES = ["Start", "Try it", "Compare", "Inside", "Scores", "Questions", "Learn", "About"]
LEVELS = ["Beginner", "Intermediate", "Expert"]
KEEP = ("pg_", "pgf_", "cmp_", "tour_", "erd_", "perf_", "ins_", "sc_", "art_", "gl_", "vid_")      # widgets whose values survive moving between slides


def settings(container):
    """Everything the person may want to change, tucked away in one pop-up (progressive disclosure)."""
    with container.popover("Settings"):
        default = str(store.auto_find_root() or "")
        path = st.text_input("Folder with the saved models", value=default, key="root_path",
                             help="The XBCI_BNCI2014_001 folder made by the Colab notebook (unzipped). You can also set XBCI_ARTIFACT_ROOT.")
        root = store.resolve_root(path)
        if root is None:
            return None, None, None
        xc = store.get_core(str(root))
        subs = store.list_subjects(str(root))
        if not subs:
            st.error("No person with both models complete.")
            return root, None, None
        sid = st.selectbox("Whose brain recordings?", subs, format_func=lambda s: f"Person {s:02d}", key="subject",
                           help="Both computer-brains were trained separately for every person.")
        level = st.radio("How much detail?", LEVELS, index=0, key="level", horizontal=True,
                         help="Beginner: simple words and pictures. Intermediate: proper terms. Expert: equations and implementation details.")
        st.caption({"Beginner": "Simple words, big pictures, no maths.", "Intermediate": "Adds the inner workings and technical terms.", "Expert": "Adds equations and implementation details."}[level])
        try:
            m = store.get_metrics(str(root), sid)
            st.markdown(f"**Person {sid:02d} · how often right**  \n{theme.chip('EEGNet ' + format(m['eegnet_test']['accuracy'], '.0%'), 'blue')} {theme.chip('CSP+LDA ' + format(m['csp_lda_test']['accuracy'], '.0%'), '')}  \n<span class='small-muted'>guessing = 25%</span>", unsafe_allow_html=True)
        except Exception:  # noqa
            pass
        st.markdown(f"<span class='small-muted'>computer: {store.get_device_str()}</span>", unsafe_allow_html=True)
    return root, sid, xc


def setup_screen():
    theme.hero("Welcome to XBCI ", "First, tell the app where the saved models are. It only takes a minute.", [theme.chip("nothing found yet", "")])
    st.markdown("""
**1.** Download the zip from Colab / Drive and **unzip** it.  
**2.** Open **Settings** (top right) and paste the path of the unzipped folder — the one that contains `models/`, `reference/`, `experiments/` … You can also set the environment variable `XBCI_ARTIFACT_ROOT` before launching.  
**3.** Just want to look around? Make a small *demo* folder:
```
python tools/make_demo_artifacts.py --out demo_artifacts
```
then paste `demo_artifacts/XBCI_BNCI2014_001`.
""")


def main():
    c2, c3 = theme.header()
    root, sid, xc = settings(c3)
    if root is None or sid is None:
        setup_screen()
        return
    with c2:
        page = st.radio("Navigate", PAGES, horizontal=True, key="nav", label_visibility="collapsed")
    theme.keep_state(KEEP)
    st.markdown("<hr style='margin:.2rem 0 .4rem 0;border:none;border-top:1px solid #dadce0'>", unsafe_allow_html=True)
    rs = str(root)
    S = dict(root=rs, sid=sid, ref=store.get_reference(rs), cn=list(xc.CLASS_NAMES), level=st.session_state.get("level", "Beginner"), xc=xc)
    if page.endswith("Start"):
        from xbci_ui.pages import home as pg
    elif page.endswith("Try it"):
        from xbci_ui.pages import playground as pg
    elif page.endswith("Compare"):
        from xbci_ui.pages import compare as pg
    elif page.endswith("Inside"):
        from xbci_ui.pages import inspector as pg
    elif page.endswith("Scores"):
        from xbci_ui.pages import performance as pg
    elif page.endswith("Questions"):
        from xbci_ui.pages import science as pg
    elif page.endswith("Learn"):
        from xbci_ui.pages import notes as pg
    else:
        from xbci_ui.pages import about as pg
    pg.render(S)


main()