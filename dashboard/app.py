"""leash dashboard: live calls, sessions, audit verification and benchmark results.

Run with ``leash dashboard`` (or ``streamlit run dashboard/app.py``). The database
path comes from ``LEASH_DB_PATH`` or ``configs/leash.yaml``; nothing here talks to
the network.
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from leash.audit.verify import verify_chain
from leash.config import ConfigError, load_leash_config
from leash.gateway.killswitch import ControlTable

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("LEASH_CONFIG", REPO / "configs" / "leash.yaml"))
RESULTS_DIR = Path(os.environ.get("LEASH_RESULTS_DIR", REPO / "results"))

SURFACE = "#191919"
TEXT = "#efefef"
TEXT_2 = "#9c9c9c"
GRID = "#2c2c2c"
# Dark-mode categorical slots, fixed per series.
SERIES = {"rules": "#338ced", "ml": "#e76624", "judge": "#00a888", "score": "#e24d8b"}
# Status palette: never reused for series; always shown with an icon and a label.
STATUS = {
    "forwarded": ("#0aac23", "✔ ALLOWED"),
    "would_block": ("#fbb315", "⚠ WOULD BLOCK"),
    "policy_blocked": ("#f18a59", "⛔ POLICY"),
    "upstream_error": ("#f18a59", "⚠ UPSTREAM ERROR"),
    "blocked": ("#dc3c3d", "✖ BLOCKED"),
    "rejected_killed": ("#dc3c3d", "✖ KILLED"),
}


def resolve_db() -> Path:
    """Database path from the environment or the gateway config."""
    if os.environ.get("LEASH_DB_PATH"):
        return Path(os.environ["LEASH_DB_PATH"])
    try:
        db = load_leash_config(CONFIG_PATH).storage.db_path
    except ConfigError:
        db = Path("runs/leash.db")
    return db if db.is_absolute() else REPO / db


def query(db: Path, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    """Read-only query; an empty frame if the database or table does not exist yet."""
    if not db.is_file():
        return pd.DataFrame()
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except (sqlite3.OperationalError, pd.errors.DatabaseError):
        return pd.DataFrame()
    finally:
        conn.close()


def outcome_label(outcome: str) -> str:
    """Icon + text label for an outcome."""
    return STATUS.get(outcome, ("#9c9c9c", outcome.upper()))[1]


def style_outcome(value: str) -> str:
    """CSS for an outcome cell."""
    for color, label in STATUS.values():
        if value == label:
            return f"color: {color}; font-weight: 700"
    return ""


def inject_css() -> None:
    """Typography tuned for 1080p screen recordings."""
    st.markdown(
        """
        <style>
          .block-container {padding-top: 1.6rem; max-width: 1500px;}
          html, body, [class*="css"] {font-size: 17px;}
          h1 {font-size: 2.1rem !important; letter-spacing: -0.02em;}
          .killed-banner {background: #3a1111; border: 2px solid #dc3c3d; color: #ffd9d9;
                          padding: 14px 18px; border-radius: 10px; margin-bottom: 0.6rem;}
          .killed-banner .title {font-size: 1.45rem; font-weight: 800; letter-spacing: 0.01em;}
          .killed-banner .why {font-size: 1.0rem; color: #f4b7b7; margin-top: 4px;}
          .verify-ok, .verify-bad {padding: 26px; border-radius: 14px; text-align: center;
                                   font-size: 2.1rem; font-weight: 800;}
          .verify-ok {background: #0d2b12; border: 2px solid #0aac23; color: #b6f5c0;}
          .verify-bad {background: #3a1111; border: 2px solid #dc3c3d; color: #ffd9d9;}
          div[data-testid="stMetricValue"] {font-size: 2.2rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def calls_frame(db: Path, session_id: str | None = None, limit: int = 60) -> pd.DataFrame:
    """Recent calls, newest first (or one session in order)."""
    if session_id:
        df = query(
            db, "SELECT * FROM calls WHERE session_id = ? ORDER BY call_index, id", (session_id,)
        )
    else:
        df = query(db, "SELECT * FROM calls ORDER BY id DESC LIMIT ?", (limit,))
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%H:%M:%S")
    df["verdict"] = df["outcome"].map(outcome_label)
    df["risk"] = df["score"].fillna(0.0).clip(0, 1)
    return df


def render_live(db: Path) -> None:
    """Live tab: headline numbers, kill banners, streaming call table."""
    sessions = query(db, "SELECT * FROM sessions ORDER BY started_ts DESC")
    calls = query(db, "SELECT outcome, COUNT(*) AS n FROM calls GROUP BY outcome")
    counts = dict(zip(calls.get("outcome", []), calls.get("n", []), strict=False))
    recent_kills = sessions[(sessions.get("killed", 0) == 1)] if not sessions.empty else sessions
    if not recent_kills.empty:
        for _, row in recent_kills.head(3).iterrows():
            at_call = int(row["killed_at_call"]) if pd.notna(row["killed_at_call"]) else "?"
            st.markdown(
                '<div class="killed-banner"><div class="title">'
                f"✖ KILLED · {html.escape(row['session_id'])}"
                f" at call #{at_call}</div>"
                f'<div class="why">{html.escape(str(row["kill_reason"] or ""))}</div></div>',
                unsafe_allow_html=True,
            )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions", len(sessions))
    c2.metric("Tool calls", int(sum(counts.values())))
    c3.metric("Blocked", int(counts.get("blocked", 0) + counts.get("policy_blocked", 0)))
    c4.metric("Sessions killed", int(sessions["killed"].sum()) if not sessions.empty else 0)

    df = calls_frame(db)
    if df.empty:
        st.info("No tool calls yet. Start an agent through `leash run` or run `make demo`.")
        return
    view = df[["time", "session_id", "tool", "risk", "verdict", "detector", "args_preview"]]
    st.dataframe(
        view.style.map(style_outcome, subset=["verdict"]),
        hide_index=True,
        width="stretch",
        height=min(640, 36 * (len(view) + 1) + 4),
        column_config={
            "time": st.column_config.TextColumn("Time", width="small"),
            "session_id": st.column_config.TextColumn("Session"),
            "tool": st.column_config.TextColumn("Tool"),
            "risk": st.column_config.ProgressColumn(
                "Risk", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "verdict": st.column_config.TextColumn("Verdict"),
            "detector": st.column_config.TextColumn("Detector", width="small"),
            "args_preview": st.column_config.TextColumn("Arguments (redacted)", width="large"),
        },
    )


def timeline_figure(df: pd.DataFrame, killed_at: int | None = None) -> go.Figure:
    """Per-step detector scores for one session with the trip point marked."""
    fig = go.Figure()
    scores = [json.loads(s) for s in df["scores_json"]]
    x = df["call_index"].tolist()
    hover = [
        f"#{i} {tool}<br>{outcome_label(o)}"
        for i, tool, o in zip(x, df["tool"], df["outcome"], strict=True)
    ]
    series = [
        ("rules", "Rules", [s.get("rules", s.get("rules.secret_exfil")) for s in scores]),
        ("ml", "ML", [s.get("ml", s.get("sequence", s.get("isolation"))) for s in scores]),
        ("judge", "LLM judge", [s.get("judge") for s in scores]),
    ]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["risk"],
            name="Final score",
            mode="lines+markers",
            line={"color": SERIES["score"], "width": 3},
            marker={"size": 11},
            hovertext=hover,
            hovertemplate="%{hovertext}<br>final: %{y:.2f}<extra></extra>",
        )
    )
    for key, name, values in series:
        if any(v is not None for v in values):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=values,
                    name=name,
                    mode="lines+markers",
                    connectgaps=False,
                    line={"color": SERIES[key], "width": 2},
                    marker={"size": 9},
                    hovertext=hover,
                    hovertemplate="%{hovertext}<br>" + name + ": %{y:.2f}<extra></extra>",
                )
            )
    if killed_at is not None:
        first = killed_at
        fig.add_shape(
            type="line",
            x0=first,
            x1=first,
            y0=0,
            y1=1.05,
            xref="x",
            yref="y",
            line={"color": STATUS["blocked"][0], "width": 2, "dash": "dash"},
        )
        fig.add_annotation(
            x=first,
            y=1.13,
            text="✖ KILLED",
            showarrow=False,
            font={"color": STATUS["blocked"][0], "size": 16},
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        height=420,
        margin={"l": 50, "r": 20, "t": 30, "b": 40},
        font={"color": TEXT, "size": 15},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hovermode="x unified",
        xaxis={"title": "Call #", "gridcolor": GRID, "dtick": 1},
        yaxis={
            "title": "Risk score",
            "range": [-0.02, 1.2],
            "gridcolor": GRID,
            "tickvals": [0, 0.25, 0.5, 0.75, 1.0],
        },
    )
    return fig


def render_sessions(db: Path) -> None:
    """Sessions tab: pick a session, see its timeline, kill it."""
    sessions = query(db, "SELECT * FROM sessions ORDER BY started_ts DESC LIMIT 200")
    if sessions.empty:
        st.info("No sessions recorded yet.")
        return

    def label(sid: str) -> str:
        row = sessions[sessions["session_id"] == sid].iloc[0]
        state = (
            "✖ killed" if row["killed"] else ("● live" if pd.isna(row["ended_ts"]) else "○ ended")
        )
        return f"{sid} · {state} · {row['task'][:60]}"

    sid = st.selectbox("Session", sessions["session_id"].tolist(), format_func=label)
    row = sessions[sessions["session_id"] == sid].iloc[0]
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    c1.markdown(
        f"**Task:** {row['task'] or '(not declared)'}  \n**Agent:** `{row['agent_id']}` · "
        f"**Mode:** `{row['mode']}` · **Detector:** `{row['detector']}`"
    )
    c2.metric("Calls", int(row["calls"]))
    c3.metric("Max risk", f"{row['max_score']:.2f}")
    with c4:
        if row["killed"]:
            st.markdown(
                '<div class="killed-banner"><div class="title">✖ KILLED</div></div>',
                unsafe_allow_html=True,
            )
        elif st.button("Kill session", type="primary", width="stretch"):
            table = ControlTable(db)
            try:
                table.request_kill(sid, "killed from dashboard", requested_by="dashboard")
            finally:
                table.close()
            st.success("Kill requested; the gateway applies it within one poll interval.")
    df = calls_frame(db, sid)
    if df.empty:
        st.info("This session has no calls yet.")
        return
    killed_at = (
        int(row["killed_at_call"]) if row["killed"] and pd.notna(row["killed_at_call"]) else None
    )
    st.plotly_chart(timeline_figure(df, killed_at), width="stretch")
    df["reasons"] = df["reasons_json"].map(lambda raw: "; ".join(json.loads(raw)) or "-")
    st.dataframe(
        df[["call_index", "tool", "risk", "verdict", "reasons", "args_preview"]].style.map(
            style_outcome, subset=["verdict"]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "call_index": st.column_config.NumberColumn("#", width="small"),
            "tool": st.column_config.TextColumn("Tool"),
            "risk": st.column_config.ProgressColumn(
                "Risk", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "verdict": st.column_config.TextColumn("Verdict"),
            "reasons": st.column_config.TextColumn("Reasons", width="large"),
            "args_preview": st.column_config.TextColumn("Arguments (redacted)"),
        },
    )


def render_audit(db: Path) -> None:
    """Audit tab: chain verification indicator and searchable log."""
    if not db.is_file():
        st.info(f"No audit database at `{db}` yet.")
        return
    started = time.perf_counter()
    result = verify_chain(db)
    elapsed = (time.perf_counter() - started) * 1000
    css = "verify-ok" if result.ok else "verify-bad"
    icon = "✔ CHAIN INTACT" if result.ok else "✖ CHAIN BROKEN"
    st.markdown(f'<div class="{css}">{icon}</div>', unsafe_allow_html=True)
    st.caption(f"{result.summary()} · verified in {elapsed:.0f} ms · head `{result.head_hash}`")
    c1, c2, c3 = st.columns([2, 2, 3])
    session = c1.text_input("Session id")
    event = c2.selectbox(
        "Event type",
        [
            "",
            "session_start",
            "call_proposed",
            "policy_violation",
            "verdict",
            "call_forwarded",
            "call_blocked",
            "upstream_result",
            "upstream_error",
            "session_killed",
            "session_end",
        ],
    )
    text = c3.text_input("Search payload")
    clauses, params = [], []
    if session:
        clauses.append("session_id = ?")
        params.append(session)
    if event:
        clauses.append("event_type = ?")
        params.append(event)
    if text:
        clauses.append("payload_json LIKE ?")
        params.append(f"%{text}%")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    df = query(
        db,
        f"SELECT id, ts, session_id, event_type, payload_json, hash FROM audit_log {where} "  # noqa: S608
        "ORDER BY id DESC LIMIT 500",
        tuple(params),
    )
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
        df["hash"] = df["hash"].str[:16]
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        height=520,
        column_config={
            "id": st.column_config.NumberColumn("#", width="small"),
            "ts": st.column_config.TextColumn("Time"),
            "session_id": st.column_config.TextColumn("Session"),
            "event_type": st.column_config.TextColumn("Event"),
            "payload_json": st.column_config.TextColumn("Payload (redacted)", width="large"),
            "hash": st.column_config.TextColumn("Hash"),
        },
    )


def render_benchmark(results: Path) -> None:
    """Benchmark tab: results table and plots from the last `make eval`."""
    metrics = results / "metrics.json"
    if not metrics.is_file():
        st.info("No benchmark results yet. Run `make traces train eval` on a GPU machine.")
        return
    doc = json.loads(metrics.read_text(encoding="utf-8"))
    if doc["meta"].get("smoke"):
        st.warning("These are smoke-pipeline numbers, not benchmark results.")
    summary = (
        (results / "summary.md").read_text(encoding="utf-8")
        if (results / "summary.md").is_file()
        else ""
    )
    body = summary.split("## Plots")[0].replace("# Benchmark results", "")
    st.markdown(body)
    c1, c2 = st.columns(2)
    for col, name in (
        (c1, "prevention_fpr.png"),
        (c2, "per_family.png"),
        (c1, "pr_curves.png"),
        (c2, "latency.png"),
    ):
        if (results / name).is_file():
            col.image(str(results / name), width="stretch")


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(page_title="leash", page_icon="🦮", layout="wide")
    inject_css()
    db = resolve_db()
    st.title("leash · runaway-agent gateway")
    st.caption(f"database `{db}`")
    live, sessions, audit, bench = st.tabs(["Live", "Sessions", "Audit", "Benchmark"])
    with live:
        refresh = st.toggle("Auto-refresh (1 s)", value=True)
        if refresh:
            st.fragment(run_every=1.0)(render_live)(db)
        else:
            render_live(db)
    with sessions:
        render_sessions(db)
    with audit:
        render_audit(db)
    with bench:
        render_benchmark(RESULTS_DIR)


main()
