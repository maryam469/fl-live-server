# ============================================================
# LIVE FEDERATED LEARNING SERVER (FedAvg) + DASHBOARD
#
# Local:   ..\..\.venv\Scripts\python.exe live_server.py
# Cloud:   Render.com uses render.yaml (port comes from $PORT)
# Dashboard:  http://<server>:8000   (open it on the projector)
#
# Two models are trained together: SENTIMENT (Positive/Negative) and
# CAPITAL (16 categories).
#
# One round:
#   1. Each client downloads the global models (version N).
#   2. Each client trains on ITS OWN messages, on its own device.
#   3. Each client sends ONLY the weight changes (positions + numbers) - never messages.
#   4. When all clients have sent (or "Aggregate now" is clicked), the server
#      averages the changes (FedAvg, weighted by number of messages) -> version N+1.
#   5. Clients download version N+1: each one now knows what the OTHER client taught.
#
# Optional: set the environment variable FL_TOKEN to a password; then clients
# must send the same token (protects a public server from strangers).
# ============================================================
import argparse
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fl_common import (CAP_FEATURES, N_FEATURES, capital_features, features,  # noqa: E402
                       from_bytes, make_model, to_bytes)

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="0.0.0.0")
ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
ap.add_argument("--min-clients", type=int, default=int(os.environ.get("FL_MIN_CLIENTS", 2)),
                help="aggregate automatically when this many clients have sent an update")
ap.add_argument("--blank", action="store_true",
                help="start from empty models instead of the pre-trained federated models")
ARGS, _ = ap.parse_known_args()
TOKEN = os.environ.get("FL_TOKEN", "")

lock = threading.Lock()
S = {
    "version": 0, "start": time.time(),
    "s_coef": None, "s_int": None,          # sentiment: (n,), (1,)
    "c_coef": None, "c_int": None,          # capital:   (16, m), (16,)
    "cap_classes": [], "packed": None,      # compressed global models of the current version
    "clients": {}, "pending": {}, "history": [], "log": [], "test": None, "base": "",
}


def log(msg):
    S["log"].append(f"{datetime.now():%H:%M:%S}  {msg}")
    S["log"] = S["log"][-200:]
    print(msg, flush=True)


def check_token(req: Request):
    if TOKEN and req.headers.get("X-FL-Token") != TOKEN:
        raise HTTPException(401, "wrong or missing FL token")


def accuracy():
    if S["test"] is None:
        return None, None
    Xs, Xc, ys, yc = S["test"]
    sa = float((make_model(S["s_coef"], S["s_int"]).predict(Xs) == ys).mean())
    ca = float((make_model(S["c_coef"], S["c_int"]).predict(Xc) == yc).mean())
    return round(sa, 4), round(ca, 4)


def pack():
    """Compress the global models once per version (downloads then reuse the bytes)."""
    S["packed"] = to_bytes(s_coef=S["s_coef"].astype(np.float32), s_int=S["s_int"],
                           c_coef=S["c_coef"].astype(np.float16), c_int=S["c_int"],
                           cap_classes=np.array(S["cap_classes"]), version=np.array(S["version"]))


def init_model():
    sent = np.load(HERE / "demo_sentiment_model.npz")
    cap = np.load(HERE / "demo_capital_model.npz")
    S["cap_classes"] = [str(c) for c in cap["classes"]]
    if ARGS.blank:
        S["s_coef"], S["s_int"] = np.zeros(N_FEATURES), np.zeros(1)
        S["c_coef"] = np.zeros((len(S["cap_classes"]), CAP_FEATURES))
        S["c_int"] = np.zeros(len(S["cap_classes"]))
        S["base"] = "empty models"
    else:
        S["s_coef"] = sent["coef"].astype(np.float64)
        S["s_int"] = sent["intercept"].astype(np.float64).reshape(1)
        # stored as float16 on the wire: start from the same rounded values the clients get
        S["c_coef"] = cap["coef"].astype(np.float16).astype(np.float64)
        S["c_int"] = cap["intercept"].astype(np.float64)
        S["base"] = "pre-trained federated models (sentiment 97%, capital 88.5%)"
    test = HERE / "demo_test_sample.csv"
    if test.exists():
        import pandas as pd
        df = pd.read_csv(test)
        df = df[df["capital"].isin(S["cap_classes"])]
        S["test"] = (features(df["text"].tolist()), capital_features(df["text"].tolist()),
                     (df["sentiment"] == "Positive").astype(int).to_numpy(),
                     np.array([S["cap_classes"].index(c) for c in df["capital"]]))
    sa, ca = accuracy()
    S["history"].append({"version": 0, "time": f"{datetime.now():%H:%M:%S}", "clients": [],
                         "messages": 0, "changed": 0, "sent_acc": sa, "cap_acc": ca})
    pack()
    log(f"Server ready. Global models v0 = {S['base']}. Waiting for {ARGS.min_clients} clients.")


def aggregate(trigger):
    """FedAvg for both models: new_global = global + sum(n_i * delta_i) / sum(n_i)."""
    ups = S["pending"]
    if not ups:
        return False
    total = sum(u["n"] for u in ups.values())
    ds, dsi = np.zeros(N_FEATURES), np.zeros(1)
    dc, dci = np.zeros_like(S["c_coef"]), np.zeros_like(S["c_int"])
    for u in ups.values():
        w = u["n"] / total
        np.add.at(ds, u["s_idx"], u["s_val"] * w)
        dsi += u["s_dint"] * w
        np.add.at(dc, (u["c_row"], u["c_col"]), u["c_val"] * w)
        dci += u["c_dint"] * w
    S["s_coef"] += ds
    S["s_int"] += dsi
    S["c_coef"] += dc
    S["c_int"] += dci
    S["version"] += 1
    changed = int(np.count_nonzero(ds) + np.count_nonzero(dc))
    names = [S["clients"][cid]["name"] for cid in ups]
    sa, ca = accuracy()
    S["history"].append({"version": S["version"], "time": f"{datetime.now():%H:%M:%S}",
                         "clients": names, "messages": int(total), "changed": changed,
                         "sent_acc": sa, "cap_acc": ca})
    for cid in ups:
        S["clients"][cid]["status"] = "update averaged - new model ready"
    S["pending"] = {}
    pack()
    log(f"FedAvg ({trigger}): averaged updates from {', '.join(names)} "
        f"({total} messages, {changed:,} weights changed) -> global models v{S['version']}")
    return True


app = FastAPI(title="Live Federated Learning Server")


@app.post("/join")
async def join(req: Request):
    check_token(req)
    body = await req.json()
    name = str(body.get("name") or "Client").strip()[:40]
    with lock:
        # same name again (page refresh / reconnect) -> same client, not a new one
        cid = next((k for k, c in S["clients"].items() if c["name"].lower() == name.lower()), None)
        if cid is None:
            cid = f"c{len(S['clients']) + 1}"
            S["clients"][cid] = {"name": name, "updates": 0}
            log(f"{name} connected")
        else:
            log(f"{name} reconnected")
        S["clients"][cid].update(status="connected", version=None, last_seen=time.time())
    return {"client_id": cid, "min_clients": ARGS.min_clients, "cap_classes": S["cap_classes"]}


@app.get("/global")
def get_global(req: Request, client_id: str = ""):
    check_token(req)
    with lock:
        data, ver = S["packed"], S["version"]
        if client_id in S["clients"]:
            c = S["clients"][client_id]
            c.update(version=ver, last_seen=time.time(), status=f"downloaded global models v{ver}")
            log(f"Server -> {c['name']}: global weights v{ver} ({len(data) / 1e6:.1f} MB)")
    return Response(data, media_type="application/octet-stream", headers={"X-Model-Version": str(ver)})


@app.post("/client_status")
async def client_status(req: Request):
    check_token(req)
    body = await req.json()
    with lock:
        c = S["clients"].get(body.get("client_id"))
        if c:
            c.update(status=str(body.get("status"))[:80], last_seen=time.time())
            if body.get("log"):
                log(f"{c['name']}: {str(body.get('status'))[:80]}")
    return {"ok": True}


def _ints(a, hi):
    a = np.asarray(a).astype(np.int64).ravel()
    if a.size and (a.min() < 0 or a.max() >= hi):
        raise HTTPException(400, "bad indices")
    return a


@app.post("/update")
async def update(req: Request, client_id: str, version: int, n: int):
    check_token(req)
    body = await req.body()
    d = from_bytes(body)
    with lock:
        c = S["clients"].get(client_id)
        if c is None:
            raise HTTPException(404, "unknown client - join first")
        if version != S["version"]:
            raise HTTPException(409, f"update is for v{version}, but the global model is now "
                                     f"v{S['version']}: download the new model and train again")
        n_cls = S["c_coef"].shape[0]
        up = {"s_idx": _ints(d["s_idx"], N_FEATURES), "s_val": d["s_val"].astype(np.float64),
              "s_dint": d["s_dint"].astype(np.float64).reshape(1),
              "c_row": _ints(d["c_row"], n_cls), "c_col": _ints(d["c_col"], CAP_FEATURES),
              "c_val": d["c_val"].astype(np.float64),
              "c_dint": d["c_dint"].astype(np.float64).reshape(n_cls),
              "n": max(int(n), 1)}
        S["pending"][client_id] = up
        c.update(status=f"sent update for v{version} - waiting for others", last_seen=time.time())
        c["updates"] += 1
        changed = up["s_idx"].size + up["c_val"].size
        log(f"{c['name']} -> Server: weight update ({changed:,} changed weights: "
            f"{up['s_idx'].size} sentiment + {up['c_val'].size} capital, {n} messages, "
            f"{len(body) / 1e3:.1f} KB). Messages stayed on the device.")
        waiting = len(S["pending"])
        if waiting >= ARGS.min_clients:
            aggregate("all clients sent")
    return {"pending": waiting, "min_clients": ARGS.min_clients, "global_version": S["version"]}


@app.post("/aggregate")
def aggregate_now(req: Request):
    check_token(req)
    done = aggregate_manual()
    return {"aggregated": done, "global_version": S["version"]}


def reset_state():
    """Back to v0 (used by the /reset endpoint and the Streamlit dashboard)."""
    with lock:
        S.update(version=0, pending={}, history=[], log=[])
        for c in S["clients"].values():
            c.update(status="server reset - download the model again", version=None)
        init_model()


def aggregate_manual():
    with lock:
        return aggregate("manual")


def status_dict():
    with lock:
        now = time.time()
        return {
            "version": S["version"], "base": S["base"], "min_clients": ARGS.min_clients,
            "token_required": bool(TOKEN),
            "clients": [{"id": cid, "name": c["name"], "status": c["status"], "version": c["version"],
                         "online": now - c["last_seen"] < 30, "updates": c["updates"],
                         "pending": cid in S["pending"]} for cid, c in S["clients"].items()],
            "pending": len(S["pending"]), "history": list(S["history"]), "log": S["log"][-60:][::-1],
        }


@app.post("/reset")
def reset(req: Request):
    check_token(req)
    reset_state()
    return {"ok": True}


@app.get("/status")
def status():
    return JSONResponse(status_dict())


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD


DASHBOARD = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live Federated Learning</title>
<style>
body{margin:0;background:#0f172a;color:#e5e7eb;font-family:Segoe UI,Arial,sans-serif}
.wrap{max-width:1300px;margin:auto;padding:22px}
h1{margin:0 0 4px;font-size:28px} .sub{color:#94a3b8;margin-bottom:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
.card{background:#1e293b;border-radius:10px;padding:16px}
.big{font-size:40px;font-weight:800;color:#38bdf8}
.lbl{color:#94a3b8;font-size:13px;text-transform:uppercase;letter-spacing:.5px}
.client{border-left:5px solid #475569}.client.on{border-color:#22c55e}.client.pend{border-color:#f59e0b}
.flow{display:flex;align-items:center;justify-content:space-around;margin:18px 0;flex-wrap:wrap;gap:8px}
.node{background:#1e293b;border-radius:10px;padding:14px 18px;text-align:center;min-width:150px}
.arrow{color:#38bdf8;font-size:24px}
table{width:100%;border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #334155;text-align:left;font-size:14px}
th{color:#94a3b8;font-weight:600}
#log{font-family:Consolas,monospace;font-size:13px;max-height:330px;overflow:auto;white-space:pre-wrap}
button{background:#3b82f6;color:#fff;border:none;border-radius:7px;padding:9px 16px;font-size:14px;cursor:pointer;margin-right:8px}
button.grey{background:#475569}
.note{color:#94a3b8;font-size:13px;margin-top:8px}
</style></head><body><div class="wrap">
<h1>🌐 Live Federated Learning: Sentiment + Capital</h1>
<div class="sub">Clients train on their own messages. Only weight updates travel to this server; messages never leave the clients.</div>
<div class="grid">
 <div class="card"><div class="lbl">Global model version</div><div class="big" id="ver">-</div><div class="note" id="base"></div></div>
 <div class="card"><div class="lbl">Updates waiting this round</div><div class="big" id="pend">-</div><div class="note" id="need"></div></div>
 <div class="card"><div class="lbl">Sentiment accuracy</div><div class="big" id="sacc">-</div><div class="note">on 3,000 check sentences</div></div>
 <div class="card"><div class="lbl">Capital accuracy (16 classes)</div><div class="big" id="cacc">-</div><div class="note">on 3,000 check sentences</div></div>
</div>
<div class="flow">
 <div class="node">📱 Clients<br><span class="note">train on own messages</span></div>
 <div class="arrow">⇢ weight updates ⇢</div>
 <div class="node">🖥️ Server<br><span class="note">FedAvg (weighted average)</span></div>
 <div class="arrow">⇢ new global weights ⇢</div>
 <div class="node">📱 All clients<br><span class="note">get what others taught</span></div>
</div>
<div class="lbl" style="margin:6px 0">Connected clients</div>
<div class="grid" id="clients"></div>
<div style="margin:16px 0"><button onclick="post('aggregate')">Aggregate now</button>
<button class="grey" onclick="if(confirm('Reset the global models to v0?'))post('reset')">Reset demo</button>
<span class="note" id="tok"></span></div>
<div class="grid">
 <div class="card"><div class="lbl">Rounds (FedAvg history)</div>
 <table><thead><tr><th>Version</th><th>Time</th><th>Clients averaged</th><th>Messages</th><th>Weights changed</th><th>Sentiment</th><th>Capital</th></tr></thead><tbody id="hist"></tbody></table></div>
 <div class="card"><div class="lbl">Live event log</div><div id="log"></div></div>
</div></div>
<script>
let TOKEN=localStorage.getItem('fl_token')||'';
async function post(u){
 let r=await fetch(u,{method:'POST',headers:{'X-FL-Token':TOKEN}});
 if(r.status==401){TOKEN=prompt('Server password (FL_TOKEN):')||'';localStorage.setItem('fl_token',TOKEN);r=await fetch(u,{method:'POST',headers:{'X-FL-Token':TOKEN}})}
 refresh()}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function pct(x){return x!=null?(x*100).toFixed(1)+'%':'-'}
async function refresh(){
 try{const s=await (await fetch('status')).json();
 ver.textContent='v'+s.version; base.textContent='started from: '+s.base;
 pend.textContent=s.pending+' / '+s.min_clients; need.textContent='aggregates automatically at '+s.min_clients;
 tok.textContent=s.token_required?'🔒 password protected':'';
 const h=s.history[s.history.length-1]; sacc.textContent=h?pct(h.sent_acc):'-'; cacc.textContent=h?pct(h.cap_acc):'-';
 clients.innerHTML=s.clients.map(c=>`<div class="card client ${c.pending?'pend':(c.online?'on':'')}"><b>${esc(c.name)}</b>
  <div class="note">${c.online?'🟢 online':'⚪ offline'} · has model ${c.version==null?'-':'v'+c.version} · updates sent: ${c.updates}</div>
  <div style="margin-top:6px">${esc(c.status)}</div></div>`).join('')||'<div class="note">No clients yet.</div>';
 hist.innerHTML=s.history.slice().reverse().map(r=>`<tr><td>v${r.version}</td><td>${r.time}</td><td>${esc(r.clients.join(', ')||'start')}</td>
  <td>${r.messages}</td><td>${r.changed.toLocaleString()}</td><td>${pct(r.sent_acc)}</td><td>${pct(r.cap_acc)}</td></tr>`).join('');
 log.textContent=s.log.join('\\n');}catch(e){}
}
refresh();setInterval(refresh,1500);
</script></body></html>"""


# The model is loaded at import time so it also works when started by another runner.
init_model()

if __name__ == "__main__":
    print(f"\nDashboard: http://localhost:{ARGS.port}  (other devices: http://<this-laptop-IP>:{ARGS.port})\n")
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning")
