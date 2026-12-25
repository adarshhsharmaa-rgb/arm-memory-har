"""Local activity lab. Run with streamlit run app/replay.py from the project root."""

import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from armhar import replay as lab
from armhar import routing as rt
from armhar.experiment import ROOT

st.set_page_config(
    page_title="Motion Lab · ARM activity recognition",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>
.stApp {background:#f6f8fa;color:#16283c}
.block-container{max-width:1450px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"] {background:#edf1f5}
[data-testid="stHeader"]{background:transparent}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#dce3e9;background:white}
h1,h2,h3{letter-spacing:-.03em}
.kicker{font-size:11px;letter-spacing:.15em;font-weight:750;color:#126953;text-transform:uppercase}
.cover{padding:22px 26px;border-radius:16px;background:#122c3c;color:#eef6fa;margin:0 0 6px}
.cover .cap {font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:#8fe0c8;font-weight:600}
.cover .activity{font-size:clamp(26px,3vw,43px);font-weight:650;line-height:1.25;margin:7px 0}
.cover .detail{font-size:14px;color:#c3d2de}
.stat{background:#fff;border:1px solid #dce3e9;border-radius:12px;padding:14px 16px}
.stat .small{color:#52657a;font-size:13px}
.stat strong{display:block;font-size:23px;letter-spacing:-.025em;margin:2px 0}
.budget{height:14px;border-radius:5px;overflow:hidden;background:#e6edf1;margin:.5rem 0}
.budget div{height:100%;background:#13876e}
</style>
""",
    unsafe_allow_html=True,
)


def note(s):
    st.markdown(f'<div class="kicker">{s}</div>', unsafe_allow_html=True)


def cards(items):
    for col, (name, value, unit) in zip(st.columns(len(items)), items, strict=True):
        col.markdown(
            f'<div class="stat"><span class="small">{name}</span><strong>{value}</strong><span class="small">{unit}</span></div>',
            unsafe_allow_html=True,
        )


def signals(x):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14)
    for index, color in enumerate(("#087d70", "#d46c36", "#5b65b6")):
        for row in [1, 2]:
            fig.add_trace(
                go.Scatter(
                    x=np.arange(128) / 50,
                    y=x[:, 3 * (row - 1) + index],
                    name="XYZ"[index],
                    legendgroup=str(index),
                    showlegend=row == 1,
                    mode="lines",
                    line={"width": 1.9, "color": color},
                    hovertemplate="%{y:.2f} σ",
                ),
                row=row,
                col=1,
            )
    fig.update_layout(
        height=340,
        margin={"l": 5, "t": 8, "r": 15, "b": 5},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.16},
        hovermode="x unified",
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
    )
    fig.update_yaxes(title_text="Acceleration · σ", row=1, col=1)
    fig.update_yaxes(title_text="Rotation · σ", row=2, col=1)
    fig.update_xaxes(title_text="Seconds from window start", row=2, col=1)
    fig.update_xaxes(gridcolor="#f0f3f5", matches="x")
    fig.update_yaxes(gridcolor="#e3e9ef", zerolinecolor="#93a8b7")
    return fig


with st.sidebar:
    note("ARM / Cortex-M4")
    st.title("Motion Lab")
    st.caption("UCI HAR · Development replay")
    available = [s for s in (17, 43, 97) if (ROOT / str(s) / "joint" / "bank.json").exists()]
    if not available:
        st.warning("Prepare a replay with armhar compare and armhar package for a completed seed.")
        st.stop()
    seed = st.selectbox("Training seed", available)
    try:
        meta, a, info, x = lab.load(seed)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        st.error(f"Cannot verify seed {seed}. Rebuild its comparison and package. {exc}")
        st.stop()
    person = st.selectbox("Participant", info["people"])
    ids = np.flatnonzero(a["subject"] == person)
    method = st.selectbox(
        "Decision rule",
        ["joint", "fixed", "memory"],
        format_func={"joint": "Joint search", "fixed": "Best fixed", "memory": "Memory only"}.get,
    )
    item = info["methods"][method]
    policy = item["policy"]
    mode = st.radio("Available memory", lab.MODES, horizontal=True)
    trace = st.selectbox("Trace", [501, 502, 503, 504, 505], disabled=mode in ("Manual", "Steady"))
    manual = 256
    if mode == "Manual":
        options = sorted({0, 256, 16384, *[p + d for p in policy["levels"] for d in (-1, 0, 1)]})
        preset = st.selectbox(
            "Try a boundary", options, index=options.index(256), format_func=lambda n: f"{n:,} B"
        )
        manual = int(
            st.number_input(
                "Exact grant in bytes", 0, 16384, preset, step=1, key=f"manual-{preset}"
            )
        )
    st.divider()
    st.caption(
        "The curves are recorded phone readings. A simulated logger shares a 16 KiB pool with inference. Each step advances 1.28 seconds."
    )
    st.caption(
        "Target · Cortex-M4 in QEMU\n\nDisplay · Cached integer scores and local policy lookup"
    )

grants = lab.allowances(a, mode, trace, manual)
codes, pred = lab.evaluate(a, policy, grants)
baseline = info["methods"]["fixed"]
fixed, fp = lab.evaluate(a, baseline["policy"], grants)
note(f"UCI HAR / Route · P{person} · Seed {seed} · {mode} · {method}")
st.title("Activity under memory pressure")
st.caption(
    "Development replay · 50 Hz · Six sensor axes · 2.56 s per window · No live board attached"
)
play = st.toggle("Play participant windows", key=f"play-{person}")


@st.fragment(run_every=1.28 if play else None)
def panel():
    key = f"window-{person}-{seed}"
    if key not in st.session_state:
        st.session_state[key] = 1
    if play:
        st.session_state[key] = st.session_state[key] % len(ids) + 1
    count = st.slider("Window", 1, len(ids), key=key, disabled=play)
    i = ids[count - 1]
    code = int(codes[i])
    model, schedule = lab.describe(code)
    guess = lab.LABELS[pred[i]] if code >= 0 else "No model fits"
    actual = lab.LABELS[a["y"][i]]
    grant = int(grants[i])
    need = int(rt.NEED[code])
    scope = ids[:count]
    s = lab.stats(a, codes, pred, scope)
    fs = lab.stats(a, fixed, fp, scope)
    st.markdown(
        f'<div class="cover"><div class="cap">Prediction · Source row {a["row"][i]} · Window {count} of {len(ids)}</div><div class="activity">{guess}</div><div class="detail">Recorded activity · {actual} &nbsp;&nbsp; / &nbsp;&nbsp; {model} · {schedule} &nbsp;&nbsp; / &nbsp;&nbsp; {rt.COST[code]:,} MACs</div></div>',
        unsafe_allow_html=True,
    )
    cards(
        [
            ("Available", f"{grant:,} B", "Contiguous grant"),
            ("Used", f"{need:,} B", "Temporary scratch"),
            ("Stored", f"{item['bank_bytes']:,} B", "Flash for the model bank"),
            ("Coverage", f"{s['coverage']:.1%}", f"{s['missed']} rejected so far"),
        ]
    )
    left, right = st.columns([1.7, 1])
    with left, st.container(border=True):
        st.subheader("Motion signals")
        st.plotly_chart(
            signals(x[i]), width="stretch", config={"displayModeBar": False}, key="waves"
        )
        st.caption(
            "Both plots share a clock. Values are standard deviations from the fit group mean."
        )
    with right, st.container(border=True):
        st.subheader("Memory decision")
        ratio = 100 * need / grant if grant else 0
        st.markdown(
            f'<div class="budget"><div style="width:{ratio}%"></div></div>', unsafe_allow_html=True
        )
        st.write(f"{need:,} of {grant:,} bytes used")
        if code < 0:
            st.warning(
                f"The smallest allowed schedule needs {min(policy['levels'])} bytes. The firmware returns NO_FIT."
            )
        elif code % 4 == 3:
            st.write(
                "Regenerate early results to use less RAM. The activity scores stay identical."
            )
        else:
            st.write("Keep recent rows and reuse their space as the filter moves forwards.")
        st.caption(f"Input entropy · {a['entropy'][i] / 4096:.3f} / 1.000")
        if len(policy["bank"]) == 1:
            st.caption("The selected bank holds one model. Only its schedule can change.")
        st.divider()
        st.markdown("**Best fixed model**")
        fm, sch = lab.describe(fixed[i])
        st.write(f"{fm} · {sch} · {rt.NEED[fixed[i]]} B")
        st.write(lab.LABELS[fp[i]] if fp[i] >= 0 else "No model fits")
        st.caption("The input, stack and 16 KiB pool remain reserved separately.")
    section = st.tabs(["Participant scores", "Workspace map", "Development comparison", "Export"])
    with section[0]:
        cards(
            [
                ("Macro-F1", f"{s['macro_f1']:.3f}", "Selected rule"),
                ("Fixed macro-F1", f"{fs['macro_f1']:.3f}", "Same windows"),
                ("Changes", str(s["switches"]), "Model or schedule"),
                ("Mean MACs", f"{s['mean_macs']:,.0f}", "Per request"),
            ]
        )
        st.caption(
            "Cumulative through the selected window. Rows show the recorded activity and columns show the prediction."
        )
        fig = go.Figure(
            go.Heatmap(
                z=s["confusion"],
                x=lab.PREDICTION_COLUMNS,
                y=lab.LABELS,
                texttemplate="%{z}",
                hovertemplate="Recorded · %{y}<br>Predicted · %{x}<br>Windows · %{z}<extra></extra>",
                colorscale=["#edf3f6", "#087d70"],
                showscale=False,
            )
        )
        fig.update_xaxes(
            tickvals=lab.PREDICTION_COLUMNS,
            ticktext=[label.replace(" ", "<br>") for label in lab.PREDICTION_COLUMNS],
            automargin=True,
        )
        fig.update_yaxes(autorange="reversed", automargin=True)
        fig.update_layout(height=360, margin={"l": 10, "t": 10, "r": 5, "b": 10})
        st.plotly_chart(fig, width="stretch", key="confusion")
    with section[1]:
        if code >= 0:
            st.table(lab.regions(code))
        st.write("Thresholds in bytes · " + ", ".join(map(str, policy["levels"])))
        st.caption(
            "Try Manual in the sidebar. Compare one byte below a threshold with the threshold itself."
        )
    with section[2]:
        results = [
            {
                "Method": k.replace("_", " ").title(),
                "OOF macro-F1": round(v["oof"]["macro_f1"], 4),
                "Bank (B)": v["bank_bytes"],
                "Mean MACs": round(v["oof"]["macs"]),
                "Models": ", ".join(v["names"]),
            }
            for k, v in info["methods"].items()
            if v["eligible"]
        ]
        st.caption(
            "Selection scores for all four route participants on five simulated logger traces. This panel stays fixed as you move the slider."
        )
        fig = go.Figure(
            go.Bar(
                x=[r["Method"] for r in results],
                y=[r["OOF macro-F1"] for r in results],
                marker_color="#12846d",
            )
        )
        fig.update_layout(
            height=275, yaxis_range=[0, 1], margin={"l": 10, "t": 10, "r": 5, "b": 10}
        )
        st.plotly_chart(fig, width="stretch", key="summary")
        st.dataframe(results, hide_index=True, width="stretch")
    with section[3]:
        manifest = {
            "mode": mode,
            "trace": trace,
            "manual_grant": manual if mode == "Manual" else None,
            "method": method,
            "seed": seed,
            "subject": int(person),
            "windows": count,
            "input": meta,
            "policy": policy,
            "confusion_rows": lab.LABELS,
            "confusion_columns": lab.PREDICTION_COLUMNS,
            "scores": s,
        }
        st.download_button(
            "Window decisions · CSV",
            lab.csv_file(a, grants, codes, pred, scope),
            "windows.csv",
            "text/csv",
        )
        st.download_button(
            "Replay manifest · JSON",
            json.dumps(manifest, indent=2),
            "replay.json",
            "application/json",
        )


panel()
