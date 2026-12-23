# Live Federated Learning: SERVER (Sentiment + Capital)

Server of the live federated learning demo. One Streamlit app does two jobs:

| URL | What |
|---|---|
| `https://<this-app>.streamlit.app/` | Live dashboard: global model version, FedAvg rounds, accuracy, clients, event log |
| `https://<this-app>.streamlit.app/api` | API the client apps talk to (download global weights, send weight updates) |

Clients never send messages, only weight updates. The server averages them (FedAvg) and
every client downloads the new global models.

Client apps: [fl-client-1](https://github.com/maryam469/fl-client-1) and [fl-client-2](https://github.com/maryam469/fl-client-2).

## Deploy on Streamlit Community Cloud
1. share.streamlit.io, then **Create app**, then **Deploy a public app from GitHub**.
2. Repository `maryam469/fl-live-server`, branch `main`, main file `streamlit_app.py`.
3. Advanced settings: Python 3.12. Optional secrets: `FL_TOKEN = "a-password"`, `FL_MIN_CLIENTS = "2"`.
4. Deploy. The sidebar of the dashboard shows the address for the clients (`.../api`).

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Dashboard at http://localhost:8501, clients use `http://<this-pc-ip>:8501/api`.
