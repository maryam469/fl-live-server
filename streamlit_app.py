# ============================================================
# SERVER as a Streamlit app (for Streamlit Community Cloud)
#
#   streamlit run server_streamlit_app.py
#
# One Streamlit app serves two things:
#   /       -> the live dashboard (server_dashboard.py)
#   /api/*  -> the federated learning API the clients talk to (live_server.py)
# Clients use:  FL_SERVER = "https://<this-app>.streamlit.app/api"
# ============================================================
import sys
from pathlib import Path

import streamlit as st
from starlette.routing import Mount

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_server  # noqa: E402  (loads the models once per process)

# The dashboard must read THIS server instance (the one serving /api). Streamlit may drop
# and re-import changed modules on reruns, which would create a second, empty server copy,
# so the instance is kept on the sys module, which is never reloaded.
sys.fl_live_server = live_server
fl_api = live_server.app

app = st.App(str(HERE / "server_dashboard.py"), routes=[Mount("/api", app=fl_api)])
