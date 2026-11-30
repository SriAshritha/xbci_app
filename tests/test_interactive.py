"""Interactive-path tests (AppTest). Usage: XBCI_ARTIFACT_ROOT=<folder> python tests/test_interactive.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tests.test_smoke import APP, AppTest

CHOOSE, GUESS = "1. Pick a signal", "2. Guess & ask"


def fresh(page):
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.radio(key="nav").set_value(page).run()
    return at


def go(at, key, label):
    at.radio(key=f"{key}__nav").set_value(label).run()
    return at


def ok(at, label):
    errs = [e.value[:200] for e in at.exception]
    print(("OK   " if not errs else "FAIL ") + label, errs or "")
    return not errs


def ask_playground(at):
    go(at, "pg", GUESS)
    at.button(key="pg_run").click().run()


def walk_all_steps(at, key):
    """Visit every slide of a pager and make sure none raises."""
    labels = list(at.radio(key=f"{key}__nav").options)
    bad = []
    for lab in labels:
        at.radio(key=f"{key}__nav").set_value(lab).run()
        if at.exception:
            bad.append((lab, [e.value[:120] for e in at.exception]))
    return bad


def main():
    good = True
    # --- every page, every slide
    for page, key in [("Start", "home"), ("Scores", "perf"), ("Questions", "sc"), ("Learn", "notes"), ("About", "about")]:
        at = fresh(page)
        bad = walk_all_steps(at, key)
        print(("OK   " if not bad else "FAIL ") + f"all slides of {page}", bad or "")
        good &= not bad
    # --- inspector for both models
    at = fresh("Inside")
    for model, key in [("EEGNet", "ins_e"), ("CSP + LDA", "ins_c")]:
        at.radio(key="ins_model").set_value(model).run()
        bad = walk_all_steps(at, key)
        print(("OK   " if not bad else "FAIL ") + f"inside / {model}", bad or "")
        good &= not bad
    # --- playground: both models, levels
    for model in ["eegnet", "csp_lda"]:
        for level in ["Beginner", "Intermediate", "Expert"]:
            at = fresh("Try it")
            at.radio(key="level").set_value(level).run()
            at.radio(key="pg_model").set_value(model).run()
            ask_playground(at)
            bad = walk_all_steps(at, "pg_story") if False else walk_all_steps(at, "pg")
            good &= ok(at, f"playground {model} / {level}") and not bad
            if bad:
                print("      ", bad)
    # edits
    at = fresh("Try it")
    at.radio(key="pg_model").set_value("eegnet").run()
    at.checkbox(key="pg_mirror").set_value(True).run()
    at.slider(key="pg_g_mu").set_value(-12).run()
    at.checkbox(key="pg_snr_on").set_value(True).run()
    ask_playground(at)
    good &= ok(at, "playground edits (mirror + mu -12 dB + noise)")
    # guessing game
    at = fresh("Try it")
    go(at, "pg", GUESS)
    at.radio(key="pg_guess").set_value("left_hand").run()
    at.button(key="pg_run").click().run()
    good &= ok(at, "playground guess game")
    # chosen target class (Intermediate shows advanced options)
    at = fresh("Try it")
    at.radio(key="level").set_value("Intermediate").run()
    at.selectbox(key="pg_tmode").set_value("a movement I choose").run()
    at.selectbox(key="pg_tcls").set_value("tongue").run()
    ask_playground(at)
    good &= ok(at, "playground target = chosen movement")
    # synthetic / upload
    at = fresh("Try it")
    at.radio(key="pg_src").set_value("Build my own signal").run()
    ask_playground(at)
    good &= ok(at, "playground synthetic")
    at = fresh("Try it")
    at.radio(key="pg_src").set_value("Upload a file").run()
    good &= ok(at, "playground upload (empty)")
    # state survives moving between slides
    at = fresh("Try it")
    at.radio(key="pg_model").set_value("csp_lda").run()
    go(at, "pg", GUESS)
    go(at, "pg", CHOOSE)
    kept = at.radio(key="pg_model").value == "csp_lda"
    print(("OK   " if kept else "FAIL ") + "choice survives slide change")
    good &= kept
    # feature mode
    at = fresh("Try it")
    at.radio(key="level").set_value("Intermediate").run()
    at.radio(key="pg_mode").set_value("Move the numbers (advanced)").run()
    bad = walk_all_steps(at, "pgf")
    print(("OK   " if not bad else "FAIL ") + "playground feature sliders", bad or "")
    good &= not bad
    # compare
    for lvl in ["Beginner", "Expert"]:
        at = fresh("Compare")
        at.radio(key="level").set_value(lvl).run()
        at.button(key="cmp_run").click().run()
        bad = walk_all_steps(at, "cmp")
        print(("OK   " if not bad else "FAIL ") + f"compare / {lvl}", bad or "")
        good &= not bad
    # subject switch
    at = fresh("Inside")
    at.selectbox(key="subject").set_value(2).run()
    good &= ok(at, "inside subject 2")
    # pure functions
    from xbci_ui import signals
    x = np.random.randn(22, 513).astype(np.float32)
    y = signals.apply_tf_gains(x, 128.0, np.full((5, 8), -6.0))
    z, _, _ = signals.apply_freq_gains(x, 128.0, {"mu": -10}, (9, 12, -6))
    arr = signals.parse_upload("a.csv", "\n".join(",".join(f"{v:.3f}" for v in r) for r in x[:, :200]).encode())
    arr2 = signals.parse_upload("a.csv", ("c" + ",c".join(str(i) for i in range(22)) + "\n" + "\n".join(",".join(f"{v:.3f}" for v in r) for r in x[:, :60].T)).encode())
    o, notes = signals.preprocess_uploaded(signals.orient_channels_first(arr2, 22), 250.0, "V", False, 128.0, 513)
    print("OK   signal helpers", y.shape, z.shape, arr.shape, arr2.shape, o.shape, notes)
    print("ALL PASSED" if good else "SOME FAILED")


if __name__ == "__main__":
    main()