# ============================================================
# Streamlit dashboard of the federated learning SERVER.
# Started by server_streamlit_app.py, which also serves the client API at /api.
# It reads the live server state directly (same Python process).
# ============================================================
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
# the server instance that serves /api (set by server_streamlit_app.py)
srv = getattr(sys, "fl_live_server", None)
if srv is None:
    import live_server as srv  # noqa: E402

st.set_page_config(page_title="FL Server Dashboard", page_icon="🌐", layout="wide")


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


st.title("🌐 Live Federated Learning: Sentiment + Capital")
st.caption("Clients train on their own messages. Only weight updates travel to this server; "
           "messages never leave the clients.")

_base = (st.context.url or "").split("?")[0].rstrip("/")
if ".streamlit.app" in _base and "/~/+" not in _base:
    _base += "/~/+"          # Streamlit Community Cloud serves custom routes under /~/+/
api_url = _base + "/api"
with st.sidebar:
    st.subheader("Server")
    st.write("Clients connect to this address:")
    st.code(api_url, language=None)
    st.caption("Paste it into the client's **Server address** box (or the FL_SERVER secret).")
    if srv.TOKEN:
        st.caption("🔒 A server password (FL_TOKEN) is required.")
    st.divider()
    if st.button("⚙️ Aggregate now", type="primary", use_container_width=True):
        st.toast("Averaged!" if srv.aggregate_manual() else "No updates waiting.")
    if st.button("🔄 Reset demo", use_container_width=True):
        srv.reset_state()
        st.toast("Server reset to v0")


@st.fragment(run_every=2)
def live():
    s = srv.status_dict()
    h = s["history"][-1] if s["history"] else {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Global model version", f"v{s['version']}", help=f"started from {s['base']}")
    c2.metric("Updates waiting this round", f"{s['pending']} / {s['min_clients']}")
    c3.metric("Sentiment accuracy", pct(h.get("sent_acc")))
    c4.metric("Capital accuracy (16 classes)", pct(h.get("cap_acc")))

    st.info("📱 **Clients** train on own messages  →  **weight updates**  →  🖥️ **Server** FedAvg  "
            "→  **new global weights**  →  📱 **All clients** get what others taught")

    st.subheader("Connected clients")
    if not s["clients"]:
        st.caption("No clients yet.")
    cols = st.columns(max(1, min(4, len(s["clients"]))))
    for i, c in enumerate(s["clients"]):
        with cols[i % len(cols)].container(border=True):
            dot = "🟠 update waiting" if c["pending"] else ("🟢 online" if c["online"] else "⚪ offline")
            st.markdown(f"**{c['name']}**")
            st.caption(f"{dot} · has model {'v' + str(c['version']) if c['version'] is not None else '-'}"
                       f" · updates sent: {c['updates']}")
            st.write(c["status"])

    st.subheader("Rounds (FedAvg history)")
    rows = [{"Version": f"v{r['version']}", "Time": r["time"],
             "Clients averaged": ", ".join(r["clients"]) or "start", "Messages": r["messages"],
             "Weights changed": r["changed"], "Sentiment": pct(r["sent_acc"]),
             "Capital": pct(r["cap_acc"])} for r in reversed(s["history"])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("Live event log")
    st.code("\n".join(s["log"][:25]) or "-", language=None, wrap_lines=True)


live()
