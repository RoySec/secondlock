import html
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

from evaluate_sim import TRAIN_END, VAL_END, fit, threshold
from simulator import BASE_FEATURES, DAY, LONG_FEATURES, NETWORK_FEATURES, make_dataset

FEATS = BASE_FEATURES + NETWORK_FEATURES + LONG_FEATURES
ATTACKS = {
    "fast_drain": "Fast drain: one account emptied in minutes",
    "many_victims": "Mass attack: many customers pay the same few accounts",
    "mule_chain": "Mule chain: stolen money hops through new accounts",
    "low_and_slow": "Low and slow: small payments over days",
}
BG, PANEL = "#070b14", "#0f172a"
CYAN, GREEN, RED, AMBER, BLUE, MUTED = "#22d3ee", "#34d399", "#fb7185", "#fbbf24", "#60a5fa", "#64748b"

st.set_page_config(page_title="SecondLock", page_icon="🔒", layout="wide")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #10213f 0%, {BG} 55%) fixed; color: #e2e8f0; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
section[data-testid="stSidebar"] {{ background: #0a1020; border-right: 1px solid #1e293b; }}
.hero {{ display:flex; align-items:center; gap:18px; margin-bottom:6px; }}
.hero .logo {{ width:58px; height:58px; border-radius:16px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, {CYAN}22, {GREEN}22); border:1px solid {CYAN}66; box-shadow: 0 0 28px {CYAN}33; }}
.hero h1 {{ margin:0; font-size:2.5rem; font-weight:800; letter-spacing:-0.03em;
  background: linear-gradient(90deg, #fff, {CYAN}); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }}
.hero p {{ margin:2px 0 0 0; color:#94a3b8; font-size:1.02rem; }}
.pill {{ margin-left:auto; padding:6px 12px; border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.08em;
  color:{AMBER}; background:{AMBER}14; border:1px solid {AMBER}55; }}
.grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin:16px 0 10px 0; }}
.card {{ background: linear-gradient(180deg, #111c33, {PANEL}); border:1px solid #1e293b; border-radius:16px; padding:16px 18px; }}
.card .label {{ font-size:.74rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase; color:#94a3b8; }}
.card .big {{ font-size:2.05rem; font-weight:800; letter-spacing:-0.02em; margin-top:6px; font-variant-numeric: tabular-nums; }}
.card .sub {{ font-size:.82rem; color:#94a3b8; margin-top:2px; }}
.card.bad {{ border-color:{RED}55; box-shadow: inset 0 0 40px {RED}12; }} .card.bad .big {{ color:{RED}; }}
.card.good {{ border-color:{GREEN}55; box-shadow: inset 0 0 40px {GREEN}12; }} .card.good .big {{ color:{GREEN}; }}
.card.warn .big {{ color:{AMBER}; }}
.bar {{ height:6px; border-radius:6px; background:#1e293b; margin-top:10px; overflow:hidden; }}
.bar > div {{ height:100%; border-radius:6px; background: linear-gradient(90deg, {CYAN}, {GREEN}); }}
.panel-title {{ font-size:.78rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color:#94a3b8; margin:4px 0 8px 2px; }}
.feed {{ display:flex; flex-direction:column; gap:8px; }}
.row {{ background:{PANEL}; border:1px solid #1e293b; border-radius:12px; padding:10px 12px; border-left-width:4px; }}
.row.stop {{ border-left-color:{GREEN}; }} .row.thru {{ border-left-color:{RED}; }} .row.fa {{ border-left-color:{AMBER}; }}
.row .top {{ display:flex; align-items:center; gap:10px; font-size:.85rem; }}
.chip {{ font-size:.66rem; font-weight:800; letter-spacing:.08em; padding:3px 8px; border-radius:6px; }}
.chip.stop {{ color:{GREEN}; background:{GREEN}1f; }} .chip.thru {{ color:{RED}; background:{RED}1f; }} .chip.fa {{ color:{AMBER}; background:{AMBER}1f; }}
.mono {{ font-family:'JetBrains Mono', monospace; font-size:.8rem; color:#cbd5e1; }}
.amt {{ margin-left:auto; font-weight:700; font-variant-numeric: tabular-nums; }}
.why {{ margin-top:5px; font-size:.8rem; color:#94a3b8; }}
.empty {{ color:{MUTED}; font-size:.9rem; padding:14px; border:1px dashed #1e293b; border-radius:12px; }}
.banner {{ margin-top:14px; padding:16px 20px; border-radius:16px; font-size:1.02rem; font-weight:600;
  background: linear-gradient(90deg, {GREEN}1c, {CYAN}12); border:1px solid {GREEN}55; }}
.banner.partial {{ background: linear-gradient(90deg, {AMBER}1c, {RED}10); border-color:{AMBER}66; }}
.steps {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:14px; margin-top:18px; }}
.step .n {{ width:30px; height:30px; border-radius:50%; background:{CYAN}1f; color:{CYAN}; font-weight:800;
  display:flex; align-items:center; justify-content:center; margin-bottom:10px; }}
.step h3 {{ margin:0 0 4px 0; font-size:1.05rem; }} .step p {{ margin:0; color:#94a3b8; font-size:.9rem; line-height:1.45; }}
.legend {{ display:flex; gap:16px; flex-wrap:wrap; font-size:.78rem; color:#94a3b8; margin:6px 2px 0 2px; }}
.legend i {{ display:inline-block; width:18px; height:3px; border-radius:3px; margin-right:6px; vertical-align:middle; }}
.stButton > button[kind="primary"] {{ background: linear-gradient(90deg, {CYAN}, #2dd4bf); color:#04121f; font-weight:800; border:0; border-radius:12px; padding:.6rem 1rem; }}
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] label p, section[data-testid="stSidebar"] label span,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"], section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stTickBarMin"], section[data-testid="stSidebar"] [data-testid="stTickBarMax"] {{ color:#cbd5e1 !important; }}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{ background:#111c33; border:1px solid #1e293b; color:#e2e8f0; }}
section[data-testid="stSidebar"] div[data-baseweb="select"] * {{ color:#e2e8f0 !important; }}
.panel-title {{ font-size:.78rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color:#94a3b8; margin:4px 0 8px 2px; }}
.callback {{ display:flex; gap:14px; align-items:center; background:linear-gradient(180deg,#111c33,{PANEL}); border:1px solid {CYAN}44;
  border-radius:16px; padding:12px 14px; margin-bottom:10px; }}
.phone {{ flex:1; background:#0b1220; border:1px solid #1e293b; border-radius:14px; padding:10px 12px; }}
.ph-head {{ font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; color:{CYAN}; font-weight:700; }}
.ph-body {{ font-size:.86rem; margin:6px 0 8px 0; color:#e2e8f0; }}
.ph-btns {{ display:flex; gap:8px; }}
.ph-btns span {{ flex:1; text-align:center; font-size:.76rem; font-weight:700; padding:6px 4px; border-radius:8px; background:#1e293b; color:#94a3b8; }}
.ph-btns span.pick {{ background:{RED}26; color:{RED}; border:1px solid {RED}66; }}
.cb-note {{ width:34%; font-size:.78rem; color:#94a3b8; line-height:1.4; }}
@media (max-width: 900px) {{ .grid {{ grid-template-columns: repeat(2, 1fr); }} .steps {{ grid-template-columns: 1fr; }} }}
</style>
"""

LOGO = f"""<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="{CYAN}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
<rect x="4" y="10.5" width="16" height="10.5" rx="3"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/><circle cx="12" cy="15.7" r="1.4" fill="{CYAN}"/></svg>"""


@st.cache_resource(show_spinner="Building six simulated banks and training two models (about 40 seconds)...")
def load():
    out = {}
    for mode in ("shared", "local"):
        df = make_dataset(scope=mode)
        train, val = df[df.t < TRAIN_END], df[(df.t >= TRAIN_END) & (df.t < VAL_END)]
        test = df[df.t >= VAL_END].copy()
        model = fit(train, FEATS)
        thr = threshold(model, val, FEATS)
        test["hold"] = (model.predict(test[FEATS], raw_score=True) >= thr).astype(int)
        out[mode] = test.reset_index(drop=True)
    return out


def apply_lock(d, freeze_receiver=True):
    """After a held attack transfer is denied by the real customer, freeze both accounts:
    later attack transfers touching them are blocked. Honest transfers are never changed."""
    frozen, eff, locked = set(), d.hold.values.copy(), np.zeros(len(d), dtype=int)
    for i, (a, h, s_, r_) in enumerate(zip(d.attack.values, d.hold.values, d.sender.values, d.receiver.values)):
        if a == "":
            continue
        if s_ in frozen or (freeze_receiver and r_ in frozen):
            eff[i], locked[i] = 1, 1
        elif h == 1:
            frozen.add(s_)
            if freeze_receiver:
                frozen.add(r_)
    return eff, locked


def when(t):
    return f"Day {int(t // DAY) + 1} · {int(t % DAY // 60):02d}:{int(t % 60):02d}"


def why(r):
    if getattr(r, "locked", 0):
        return "Blocked: account frozen after an earlier confirmed fraud hold"
    out = []
    if r.new_device: out.append("first use of this device")
    if r.amount_ratio >= 5: out.append(f"{r.amount_ratio:.0f}x the customer's usual amount")
    if r.bal_frac >= 0.4: out.append(f"{r.bal_frac:.0%} of the balance")
    if r.sender_out_1h_frac >= 0.6 and r.sender_txn_10m >= 2: out.append("account draining within the hour")
    if r.recv_senders_60m >= 5: out.append(f"{int(r.recv_senders_60m)} different senders paid this receiver within an hour")
    if r.recv_senders_72h >= 4 and r.recv_senders_60m < 5: out.append(f"{int(r.recv_senders_72h)} different senders paid this receiver in 3 days")
    if r.dev_newrecv_prior >= 2: out.append(f"{int(r.dev_newrecv_prior)} earlier payments to new receivers from this device")
    if r.recv_prior_count <= 5 and r.new_receiver: out.append("receiver is a new account")
    if r.passthru >= 0.8: out.append("money received minutes ago is being forwarded")
    if r.new_recv_72h >= 3: out.append(f"{int(r.new_recv_72h)} new receivers in 3 days")
    return "; ".join(out).capitalize() if out else "Unusual overall pattern (model score)"


def cards_html(stolen_off, stolen_on, held, total, fa, honest, kind_label):
    saved = 1 - stolen_on / stolen_off if stolen_off else 0
    pct = int(round(100 * held / total)) if total else 0
    return f"""<div class="grid">
<div class="card bad"><div class="label">Without SecondLock</div><div class="big">Tk {stolen_off:,.0f}</div><div class="sub">leaves customers' accounts</div></div>
<div class="card good"><div class="label">With SecondLock</div><div class="big">Tk {stolen_on:,.0f}</div><div class="sub">{saved:.0%} of the stolen money kept safe</div></div>
<div class="card"><div class="label">Attack transfers stopped</div><div class="big">{held} <span style="font-size:1.1rem;color:#94a3b8">of {total}</span></div>
<div class="bar"><div style="width:{pct}%"></div></div></div>
<div class="card warn"><div class="label">Honest transfers wrongly held</div><div class="big">{fa}</div><div class="sub">of {honest:,} honest transfers</div></div>
</div>"""


def feed_html(seen):
    d = seen[(seen.attack != "") | (seen.hold == 1)]
    n_lock = int(d.locked.sum())
    d = d[d.locked == 0].tail(8).iloc[::-1]
    rows = []
    if n_lock:
        rows.append(f'<div class="row stop"><div class="top"><span class="chip stop">FROZEN</span>'
                    f'<span style="font-weight:600">{n_lock} more attack transfer{"s" if n_lock != 1 else ""} blocked</span></div>'
                    f'<div class="why">The accounts involved were frozen after the first confirmed fraud hold.</div></div>')
    if d.empty and not rows:
        return '<div class="empty">Watching transfers... nothing suspicious yet.</div>'
    for r in d.itertuples():
        if r.attack != "" and r.hold == 1: kind, chip = "stop", "STOPPED"
        elif r.attack != "": kind, chip = "thru", "GOT THROUGH"
        else: kind, chip = "fa", "FALSE ALARM"
        reason = why(r) if r.hold == 1 else "Not flagged by the model"
        rows.append(f'<div class="row {kind}"><div class="top"><span class="chip {kind}">{chip}</span>'
                    f'<span class="mono">{html.escape(r.sender)} → {html.escape(r.receiver)}</span>'
                    f'<span style="color:#64748b;font-size:.78rem">{when(r.t)}</span>'
                    f'<span class="amt">Tk {r.amount:,.0f}</span></div><div class="why">{html.escape(reason)}</div></div>')
    return '<div class="feed">' + "".join(rows) + "</div>"


def layout(gev):
    """Attack subgraph in the centre, honest context on an outer ring."""
    atk = gev[gev.attack != ""]
    ga = nx.DiGraph()
    ga.add_edges_from(zip(atk.sender, atk.receiver))
    pos = {n: (0.55 * x, 0.5 * y) for n, (x, y) in nx.spring_layout(ga, seed=3, k=0.9 / max(len(ga) ** 0.5, 1)).items()} if len(ga) else {}
    ctx = gev[gev.attack == ""]
    pairs = list(dict.fromkeys(zip(ctx.sender, ctx.receiver)))
    for i, (u, v) in enumerate(pairs):
        th = 2 * np.pi * i / max(len(pairs), 1)
        for node, off in ((u, 0.0), (v, 0.11)):
            if node not in pos:
                pos[node] = (1.12 * np.cos(th + off), 0.9 * np.sin(th + off))
    return pos


def draw(gev, pos, cut):
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=110)
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    e = gev[gev.t <= cut]
    g = nx.DiGraph()
    for r in e.itertuples():
        g.add_edge(r.sender, r.receiver)
    atk = e[e.attack != ""]
    mules, victims = set(atk.receiver), set(atk.sender)
    nodes = list(g.nodes)
    for n_set, color, size in [([n for n in nodes if n not in mules and n not in victims], "#64748b", 55),
                               ([n for n in nodes if n in victims and n not in mules], BLUE, 120),
                               ([n for n in nodes if n in mules], RED, 280)]:
        if n_set:
            nx.draw_networkx_nodes(g, pos, nodelist=n_set, node_color=color, node_size=size * 3.4, alpha=0.13, ax=ax)
            nx.draw_networkx_nodes(g, pos, nodelist=n_set, node_color=color, node_size=size, ax=ax,
                                   edgecolors="#0b1220", linewidths=0.8)
    for mask, c, w, a in [
        ((e.attack == "") & (e.hold == 0), "#475569", 1.1, 0.9),
        ((e.attack != "") & (e.hold == 0), RED, 2.6, 1.0),
        ((e.attack == "") & (e.hold == 1), AMBER, 2.4, 1.0),
        ((e.attack != "") & (e.hold == 1), GREEN, 2.6, 1.0),
    ]:
        edges = list(zip(e[mask].sender, e[mask].receiver))
        if edges:
            nx.draw_networkx_edges(g, pos, edgelist=edges, edge_color=c, width=w, alpha=a, arrows=True,
                                   arrowsize=11, ax=ax, node_size=90)
    for (u, v), k in atk.groupby(["sender", "receiver"]).size().items():
        if k > 1 and u in pos and v in pos:
            ax.text((pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2 + 0.05, f"x{k}",
                    color="#e2e8f0", fontsize=8, ha="center", fontweight="bold")
    for n in mules:
        if n in pos:
            ax.text(pos[n][0], pos[n][1] + 0.1, n, color="#fca5a5", fontsize=7, ha="center", va="bottom")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.05, 1.05)
    ax.set_axis_off()
    fig.tight_layout(pad=0.4)
    return fig


st.markdown(CSS, unsafe_allow_html=True)
st.markdown(f"""<div class="hero"><div class="logo">{LOGO}</div><div><h1>SecondLock</h1>
<p>When the OTP fails, this is the second lock: an AI check that holds suspicious transfers before the money moves.</p></div>
<span class="pill">SIMULATED DATA</span></div>""", unsafe_allow_html=True)

data = load()

with st.sidebar:
    st.markdown("### Attack simulator")
    qp = st.query_params
    kind = st.selectbox("Attack type", list(ATTACKS), format_func=ATTACKS.get,
                        index=list(ATTACKS).index(qp.get("attack")) if qp.get("attack") in ATTACKS else 0)
    delay = st.slider("Replay speed (seconds per step)", 0.0, 0.4, 0.12)
    share = st.checkbox("Banks share receiver-level signals", value=qp.get("share") != "0",
                        help="ON: banks pool only hashed receiver IDs and distinct-payer counts. OFF: this bank sees only "
                             "its own customers' transfers.")
    lock = st.checkbox("Freeze accounts after the first confirmed fraud hold", value=True,
                       help="Assumes the call-back reaches the real customer, who says 'not me'.")
    go = st.button("Launch attack", type="primary", width="stretch") or qp.get("autostart") == "1"
    st.caption("Six simulated banks. Each click replays a different attack from held-out test days. All customers, banks and "
               "transfers are simulated.")

if "n" not in st.session_state:
    st.session_state.n = 0
if not go:
    st.markdown(f"""<div class="steps">
<div class="card step"><div class="n">1</div><h3>An attacker gets past the OTP</h3><p>Money starts leaving accounts, even though every login and OTP check looked normal.</p></div>
<div class="card step"><div class="n">2</div><h3>SecondLock scores every transfer</h3><p>It checks device, amounts, speed, multi-day behaviour, and who else is paying the same receiver.</p></div>
<div class="card step"><div class="n">3</div><h3>Risky transfers are held and explained</h3><p>The customer is called back. If it is fraud, both accounts freeze and the rest of the money stays put.</p></div>
</div>
<div class="banner" style="margin-top:18px;background:#111c33;border-color:#1e293b;font-weight:500">
Choose an attack in the sidebar and press <b>Launch attack</b>.</div>""", unsafe_allow_html=True)
    st.stop()

st.session_state.n += 1
mode = "shared" if share else "local"
other_mode = "local" if share else "shared"
ids = sorted(data[mode][data[mode].attack == kind].attack_id.unique())
aid = int(np.random.default_rng(st.session_state.n).choice(ids))


def make_win(m):
    d = data[m]
    atk_ = d[d.attack_id == aid]
    w = d[(d.t >= atk_.t.min() - 60) & (d.t <= atk_.t.max() + 10) & d.attack_id.isin([-1, aid])]
    if lock:
        eff_, lk_ = apply_lock(w.sort_values("t"), freeze_receiver=(m == "shared"))
        return w.sort_values("t").assign(hold=eff_, locked=lk_)
    return w.assign(locked=0)


win = make_win(mode)
win_other = make_win(other_mode)
honest_sample = win[(win.attack == "") & (win.hold == 0)].sample(
    n=min(14, int(((win.attack == "") & (win.hold == 0)).sum())), random_state=aid)
gev = pd.concat([win[win.attack != ""], win[(win.attack == "") & (win.hold == 1)].tail(5), honest_sample]).sort_values("t")
pos = layout(gev)

cards_slot = st.empty()
prog_slot = st.empty()
left, right = st.columns([1.15, 1])
left.markdown('<div class="panel-title">Transfer network</div>', unsafe_allow_html=True)
graph_slot = left.empty()
left.markdown(f"""<div class="legend"><span><i style="background:{GREEN}"></i>attack stopped</span>
<span><i style="background:{RED}"></i>attack got through</span><span><i style="background:{AMBER}"></i>false alarm</span>
<span><i style="background:#334155"></i>honest</span><span style="color:{RED}">● receiving account</span>
<span style="color:{BLUE}">● victim</span></div>""", unsafe_allow_html=True)
right.markdown('<div class="panel-title">Live decisions</div>', unsafe_allow_html=True)
callback_slot = right.empty()
feed_slot = right.empty()
banner_slot = st.empty()

N = 30
t_lo, t_hi = win.t.min(), win.t.max()
for i in range(1, N + 1):
    cut = t_lo + (t_hi - t_lo) * i / N
    seen = win[win.t <= cut]
    fraud = seen[seen.attack != ""]
    stolen_off = fraud.amount.sum()
    stolen_on = fraud[fraud.hold == 0].amount.sum()
    fa = int(((seen.attack == "") & (seen.hold == 1)).sum())
    honest_n = int((seen.attack == "").sum())
    cards_slot.markdown(cards_html(stolen_off, stolen_on, int(fraud.hold.sum()), len(fraud), fa, honest_n, kind),
                        unsafe_allow_html=True)
    prog_slot.progress(i / N, text=f"Replaying {ATTACKS[kind].split(':')[0].lower()} · {when(cut)}")
    fig = draw(gev, pos, cut)
    graph_slot.pyplot(fig)
    plt.close(fig)
    first = fraud[(fraud.hold == 1) & (fraud.locked == 0)].head(1)
    if len(first):
        f = first.iloc[0]
        note = ("Customer replied <b>not me</b>. Both accounts are frozen." if lock else
                "Customer replied <b>not me</b>. (Account freeze is switched off in this replay.)")
        callback_slot.markdown(f"""<div class="callback"><div class="phone"><div class="ph-head">Your bank · secure call-back</div>
<div class="ph-body">Did you just send <b>Tk {f.amount:,.0f}</b> to account <span class="mono">{html.escape(str(f.receiver))}</span>?</div>
<div class="ph-btns"><span>Yes, it was me</span><span class="pick">No, not me</span></div></div>
<div class="cb-note">The transfer is held and the customer is checked on a separate channel. {note}</div></div>""",
                               unsafe_allow_html=True)
    feed_slot.markdown(feed_html(seen), unsafe_allow_html=True)
    if delay:
        time.sleep(delay)

prog_slot.empty()
fo = win_other[win_other.attack != ""]
saved_other = 1 - fo[fo.hold == 0].amount.sum() / fo.amount.sum() if fo.amount.sum() else 0
other_label = "each bank on its own" if share else "banks sharing receiver signals"
saved = 1 - stolen_on / stolen_off if stolen_off else 0
cls = "" if saved >= 0.8 else "partial"
banner_slot.markdown(
    f'<div class="banner {cls}">Replay finished: SecondLock kept <b>{saved:.0%}</b> of the attacker\'s money '
    f'in customers\' accounts, with <b>{fa}</b> honest transfer{"s" if fa != 1 else ""} held in the same window.'
    f'{"" if saved >= 0.8 else " This attack type is harder for the model, and the demo shows it openly."}'
    f'<div style="font-weight:500;color:#94a3b8;margin-top:6px;font-size:.92rem">Same attack, {other_label}: '
    f'{saved_other:.0%} of the money kept.</div></div>',
    unsafe_allow_html=True)