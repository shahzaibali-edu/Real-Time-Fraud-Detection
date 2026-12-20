"""Read-only Streamlit dashboard for saved Part 3 results."""
from pathlib import Path
from html import escape
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "Model_Results"
st.set_page_config(page_title="Fraud monitor", page_icon="🛡️", layout="wide")
st.html("""
<style>
.stMainBlockContainer{max-width:1240px;padding-top:3.8rem;padding-bottom:2rem}
h1{letter-spacing:-.045em;font-size:2.1rem!important}
h3{letter-spacing:-.025em}
[data-baseweb="tab-list"]{gap:26px}
[data-baseweb="tab-highlight"]{background:#169b89!important}
[data-baseweb="tab"][aria-selected="true"]{color:#149b89!important}
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:5px 0}
.tile{border:1px solid #8694a53d;border-radius:15px;padding:17px 19px;line-height:1.4}
.tile:first-child{background:#103749;color:#fff;border-color:#103749}
.tile strong{display:block;font-size:clamp(23px,2.4vw,34px);letter-spacing:-.045em;font-weight:650;margin:5px 0}
.tile small,.tile span{display:block;font-size:13px;opacity:.8}
.tier{display:inline-block;font-size:12px;font-weight:650;line-height:22px;padding:0 10px;border-radius:20px}
.Low{color:#08684e;background:#d6f5e9}.Medium{color:#8d4a03;background:#fff0cd}.High{color:#a32640;background:#ffe2e7}
.scroll{overflow:auto;max-height:410px;border:1px solid #8694a53d;border-radius:13px}
.scroll table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
.scroll th,.scroll td{padding:11px 14px;white-space:nowrap;text-align:left;border:0;border-bottom:1px solid #8694a530}
.scroll th{position:sticky;top:0;background:#edf3f6;color:#344c5a;font-size:13px;z-index:1}
.scroll tr:hover{background:#149b890c}
.scroll tr:last-child td{border-bottom:0}
@media(max-width:760px){.summary{grid-template-columns:1fr 1fr}.tile{padding:12px}.tile span{font-size:12px}[data-baseweb="tab-list"]{gap:12px}}
</style>""")

def safe(x):
    return escape(str(x))

def cards(items):
    st.html('<div class="summary">'+''.join(
        f'<div class="tile"><span>{safe(label)}</span><strong>{safe(value)}</strong><small>{safe(note)}</small></div>'
        for label,value,note in items)+'</div>')

def table(headers, rows):
    def cell(v):
        if str(v) in ("Low","Medium","High"):
            return f'<span class="tier {v}">{v}</span>'
        return safe(v)
    head=''.join(f'<th>{safe(h)}</th>' for h in headers)
    body=''.join('<tr>'+''.join(f'<td>{cell(v)}</td>' for v in row)+'</tr>' for row in rows)
    st.html(f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')

def pct(v):
    return "—" if v is None else f"{v:.2%}"

@st.cache_data(show_spinner=False,max_entries=2)
def load(path,mtime):
    return pd.read_csv(path,dtype={"txn_id":str}).rename(columns={"recommended_action":"action"})

cfg_path=ROOT/"Models/risk_config.json"
if not cfg_path.exists():
    st.error("Place this dashboard in your project folder beside Models and results.")
    st.stop()
cfg=json.loads(cfg_path.read_text())
st.title("Real-Time Fraud Detection")
monitor,history,insights=st.tabs(["Fraud monitor","Historical trends","Model & actions"])

def render_monitor():
    official=(RESULTS/"stream_metrics.json").exists() and (RESULTS/"stream_results.csv").exists()
    prefix="stream" if official else "sample"
    path=RESULTS/f"{prefix}_results.csv"
    mp=RESULTS/f"{prefix}_metrics.json"
    if not path.exists() or not mp.exists():
        st.info("Add the saved results CSV and metrics JSON to the results folder.")
        return
    m=json.loads(mp.read_text())
    df=load(path,path.stat().st_mtime_ns)
    if df.empty or len(df)!=m["rows"]:
        st.error("The saved feed and summary have different row counts. Check the saved files.")
        return
    flag=m["flagged"]
    block=m.get("blocked_high_only",m.get("blocked"))
    total=len(df)
    found=flag["tp"]
    actual=found+flag["fn"]
    ap=m.get("pr_auc",m.get("pr_auc_average_precision"))
    st.caption("Full stream results · Saved transactions" if official else "Sample results only · Development preview")
    cards([("Transactions",f"{total:,}",f"{actual:,} confirmed fraud cases"),
           ("Fraud caught",pct(flag["recall"]),f"{found:,} of {actual:,} cases flagged"),
           ("Flagged",f"{flag['tp']+flag['fp']:,}","Medium + high risk"),
           ("Block recommendations",f"{block['tp']+block['fp']:,}","High risk only")])
    st.subheader("Transaction replay")
    state=st.session_state
    if state.get("feed_id")!=(prefix,path.stat().st_mtime_ns):
        state.update(feed_id=(prefix,path.stat().st_mtime_ns),cursor=total,playing=False)
    # Group stored records in the same order as the original 50-row stream.
    a,b,c,d=st.columns([1.15,1,1,1.7])
    if a.button("Pause" if state.playing else ("Replay" if state.cursor==total else "Play"),width="stretch",type="primary"):
        if state.cursor==total:
            state.cursor=0
        state.playing=not state.playing
        st.rerun()
    if b.button("Next 50",disabled=state.playing or state.cursor>=total,width="stretch"):
        state.cursor=min(total,state.cursor+50)
        st.rerun()
    if c.button("Show all",width="stretch"):
        state.cursor=total
        state.playing=False
        st.rerun()
    choice=d.selectbox("Filter transactions",["All transactions","Flagged only","High risk only"],label_visibility="collapsed")
    @st.fragment(run_every=0.8 if state.playing else None)
    def feed():
        if state.playing:
            state.cursor=min(total,state.cursor+50)
            if state.cursor==total:
                state.playing=False
                st.rerun()
        shown=df.iloc[:state.cursor]
        risk=shown["risk_tier"]
        alerts=risk.isin(cfg["flagged_tiers"])
        high=risk.eq("High")
        view=shown[alerts] if choice=="Flagged only" else shown[high] if choice=="High risk only" else shown
        st.progress(state.cursor/total,text=f"{state.cursor:,} of {total:,} replayed   ·   {alerts.sum():,} flagged   ·   {high.sum():,} high risk")
        if view.empty:
            st.info("No matching alerts yet. Continue the replay or select All transactions.")
            return
        rows=[(r.trans_date_trans_time,f"${r.amt:,.2f}",str(r.category).replace("_"," ").title(),r.risk_tier,r.action,f"{r.fraud_prob:.4f}",r.txn_id,f"{r.latency_ms:.3f}") for r in view.tail(25).iloc[::-1].itertuples()]
        table(["Time","Amount","Category","Risk","Recommended action","Score","ID","Latency (ms)"],rows)
        st.caption("Latest 25 matches, newest first. Higher scores indicate higher risk. Scores are not calibrated probabilities.")
    feed()
    with st.expander("Detection quality and false alarms"):
        st.write(f"Of {actual:,} fraud cases, {found:,} were flagged and {flag['fn']:,} were missed.")
        table(["Policy","Precision","Recall","F1","False alarms","False positive rate"],
              [(name,pct(x["precision"]),pct(x["recall"]),f"{x['f1']:.3f}",f"{x['false_alarms']:,}",pct(x["fpr"])) for name,x in [("Medium + High",flag),("High only",block)]])
        st.caption("Precision measures how many alerts were correct. Recall measures how much fraud was caught.")
        if ap is not None:
            st.write(f"PR-AUC  {ap:.4f}")
    bench=RESULTS/("latency_benchmark.csv" if official else "preliminary_latency.csv")
    if bench.exists():
        with st.expander("Processing speed"):
            data=pd.read_csv(bench)
            if "p95_ms" in data:
                st.write("The goal is to process 95% of batches in under 100 ms.")
                table(["Batch size","Mean (ms)","Median (ms)","95th percentile (ms)","99th percentile (ms)","Goal"],
                    [(r.batch_size,f"{r.mean_ms:.3f}",f"{r.p50_ms:.3f}",f"{r.p95_ms:.3f}",f"{r.p99_ms:.3f}","Met" if r.p95_ms<100 else "Missed") for r in data.itertuples()])
                st.bar_chart(data.set_index("batch_size")[["p95_ms"]].rename(columns={"p95_ms":"95th percentile (ms)"}),color="#14877b",height=220)
            else:
                st.dataframe(data,hide_index=True)
    with st.expander("Risk distribution and recorded latency"):
        st.bar_chart(df.risk_tier.value_counts().rename("Transactions"),color="#14877b",height=220)
        st.caption("Mean saved latency in milliseconds for each consecutive group of 50 transactions.")
        st.line_chart(df.latency_ms.groupby(df.index//50+1).mean().rename("Latency (ms)"),color="#14877b",height=200)

with monitor:
    render_monitor()
with history:
    st.subheader("Historical transaction patterns")
    paths=sorted((ROOT/"EDA_Charts").glob("*.png"))
    if paths:
        pick=st.selectbox("Explore a chart",paths,format_func=lambda p:p.stem.split("_",1)[-1].replace("_"," ").capitalize())
        st.image(str(pick),width="stretch")
        st.caption("Historical analysis by Rija Faisal. These charts use the training period.")
    else:
        st.info("Place the historical charts in EDA_Charts.")
with insights:
    st.subheader("How risk scores guide decisions")
    lo,hi=cfg["cutoffs"]["medium"],cfg["cutoffs"]["high"]
    table(["Risk","Model score","Recommended action"],[(t,s,cfg["tiers"][t]) for t,s in [
        ("Low",f"Below {lo:.6f}"),("Medium",f"{lo:.6f} to below {hi:.6f}"),("High",f"{hi:.6f} and above")]])
    st.caption("Medium risk triggers a verification code. High risk recommends a block and an analyst alert.")
    st.subheader("Model validation")
    v=cfg["validation"]
    st.write(f"{cfg['model_name']} · {v['rows']:,} validation transactions · {pct(v['flagged']['recall'])} recall · {v['pr_auc']:.4f} PR-AUC")
    options={"Model comparison":("pr_curves","model_comparison"),"Feature importance":("feature_importance","feature_importance"),"Removing features":("feature_ablation","feature_ablation"),"Classification errors":("confusion_matrices",None),"Threshold selection":("cutoff_tradeoff","tier_summary")}
    key=st.selectbox("View analysis",list(options))
    chart,details=options[key]
    img=MODELS/(chart+".png")
    if img.exists():
        st.image(str(img),width="stretch")
    if details and (MODELS/(details+".csv")).exists():
        st.dataframe(pd.read_csv(MODELS/(details+".csv")),hide_index=True,width="stretch")
    if not img.exists():
        st.caption(f"Chart unavailable — {img.name}")
st.divider()
st.caption("BDA 404  ·  Rija Faisal, Shahzaib Ali & Ahtisham Ul Hassan")
