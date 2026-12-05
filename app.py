import streamlit as st
import pandas as pd
import numpy as np
import json,re
from openai import OpenAI
from engine import ssr,ks,benchmark
st.set_page_config(page_title="HBM Research Lab",layout="wide")
st.title("HBM Research Lab")
st.caption("Synthetic behavioral experiments • Semantic similarity rating • Human validation")
with st.sidebar:
    base=st.text_input("Chat API base URL","https://api.openai.com/v1")
    key=st.text_input("Chat API key",type="password")
    model=st.text_input("Chat model","gpt-4o")
    eb=st.text_input("Embedding API base URL","https://api.openai.com/v1")
    ek=st.text_input("Embedding API key",type="password")
    em=st.text_input("Embedding model","text-embedding-3-small")
    temp=st.number_input("LLM temperature",0.,2.,.5)
    reps=st.number_input("Samples per persona",1,10,2)
setup,results,validation,method=st.tabs(["Experiment design","Results","Human benchmark","Methodology"])
with setup:
    sector=st.text_input("Industry","Personal care")
    role=st.text_input("Stakeholder","Consumer")
    question=st.text_input("Research question","How likely are you to purchase this product?")
    st.download_button("Concept template","survey_id,stimulus\nA,Affordable refillable shampoo\nB,Premium fragrance-free shampoo\nC,Travel-sized shampoo\n","concepts.csv")
    st.download_button("Persona template","persona_id,age,income,region\nP1,25,low,urban\nP2,45,middle,rural\nP3,60,high,urban\n","personas.csv")
    cf=st.file_uploader("Concept CSV",type="csv")
    pf=st.file_uploader("Persona CSV",type="csv")
    default=[[f"I {x} purchase it." for x in ["would definitely not","probably would not","might or might not","probably would","would definitely"]],[f"Buying it is {x}." for x in ["out of the question","unlikely","uncertain","likely","almost certain"]],[f"My purchase intention is {x}." for x in ["absent","low","moderate","high","very high"]],[f"I am {x} to buy it." for x in ["not at all inclined","slightly inclined","undecided whether","quite inclined","fully inclined"]],[f"The chance I buy it is {x}." for x in ["negligible","small","unclear","good","very strong"]],[f"I {x} buying it." for x in ["reject","doubt I would consider","am undecided about","would consider","am committed to"]]]
    anchors=st.text_area("Anchor sets (JSON; five ordered statements per set). Edit for each construct.",json.dumps(default,indent=2),height=220)
    modes=st.multiselect("Methods",["SSR","DLR","FLR"],default=["SSR","DLR","FLR"])
    demographics=st.checkbox("Include persona attributes",True)
    if cf and pf:
        concepts=pd.read_csv(cf,dtype=str).fillna("")
        personas=pd.read_csv(pf,dtype=str).fillna("")
        st.write(f"{len(concepts)} concepts × up to {len(personas)} personas × {reps} repeats")
        if st.button("Run experiment",type="primary"):
            try:
                assert key and modes,"API key and methods required"
                assert {"survey_id","stimulus"}<=set(concepts) and "persona_id" in personas,"Invalid CSV schema"
                aa=json.loads(anchors)
                assert aa and all(len(a)==5 and all(isinstance(t,str) and t.strip() for t in a) for a in aa),"Invalid anchors"
                chat=OpenAI(api_key=key,base_url=base,timeout=60)
                emb=OpenAI(api_key=ek or key,base_url=eb,timeout=60)
                def ask(sys,msg,t=temp):
                    return chat.chat.completions.create(model=model,messages=[{"role":"system","content":sys},{"role":"user","content":msg}],temperature=t,top_p=.9).choices[0].message.content.strip()
                def embed(texts):
                    return [x.embedding for x in emb.embeddings.create(model=em,input=texts).data]
                av=np.array(embed(sum(aa,[]))).reshape(len(aa),5,-1) if "SSR" in modes else None
                rows=[]
                st.session_state["rows"]=rows
                status=st.empty()
                for _,c in concepts.iterrows():
                    panel=personas[personas.survey_id==c.survey_id] if "survey_id" in personas else personas
                    for _,p in panel.iterrows():
                        sys=f"Act as a survey respondent, stakeholder: {role}, industry: {sector}. Reply from this perspective, not as an adviser."
                        if demographics: sys+=" Attributes: "+json.dumps(p.drop(labels=["persona_id","survey_id"],errors="ignore").to_dict())
                        msg=f"Concept: {c.stimulus}\nQuestion: {question}"
                        for i in range(reps):
                            text=ask(sys,msg+"\nReply briefly in natural language, without a numeric rating.") if set(modes)&{"SSR","FLR"} else ""
                            for m in modes:
                                if m=="SSR": probs=ssr(embed([text])[0],av)
                                else:
                                    scale="\n".join(f"{j+1}: {a}" for j,a in enumerate(aa[0]))
                                    raw=ask(sys if m=="DLR" else "You are a Likert rating expert.",(msg if m=="DLR" else "Response: "+text)+"\n"+scale+"\nReturn only one integer 1–5.",temp if m=="DLR" else .3)
                                    if not re.fullmatch("[1-5]",raw): raise ValueError("Invalid numeric model response")
                                    probs=np.eye(5)[int(raw)-1]
                                rows.append(dict(survey_id=c.survey_id,persona_id=p.persona_id,repeat=i,method=m,response=text if m!="DLR" else raw,**{f"p{j+1}":v for j,v in enumerate(probs)},score=float(probs@np.arange(1,6)),**{"persona_"+k:v for k,v in p.items() if k not in ["persona_id","survey_id"]}))
                                status.write(f"{len(rows)} method observations completed")
                st.success("Experiment complete")
            except Exception as e: st.error(f"Run stopped: {e}. Completed observations remain available.")
with results:
    upload=st.file_uploader("Reload prior results",type="csv")
    df=pd.read_csv(upload,dtype={"survey_id":str,"persona_id":str}) if upload else pd.DataFrame(st.session_state.get("rows",[]))
    if not df.empty:
        st.download_button("Export raw observations",df.to_csv(index=False),"observations.csv")
        st.dataframe(df)
        st.subheader("Mean ratings by concept and method")
        st.bar_chart(df.groupby(["survey_id","method"]).score.mean().unstack())
        sid=st.selectbox("Concept",df.survey_id.unique())
        st.bar_chart(df[df.survey_id==sid].groupby("method")[[f"p{i}" for i in range(1,6)]].mean().T)
        cols=[c for c in df if c.startswith("persona_") and c!="persona_id"]
        if cols:
            col=st.selectbox("Subgroup",cols)
            st.dataframe(df.groupby([col,"method"]).score.agg(["mean","count"]))
    else: st.info("Run an experiment or upload observations. No simulated results are prefilled.")
with validation:
    st.write("Upload independent human ratings with survey_id, rating (integer 1–5), one row per respondent.")
    hf=st.file_uploader("Human benchmark CSV",type="csv")
    if hf and not df.empty:
        try:
            h=pd.read_csv(hf,dtype={"survey_id":str})
            h.rating=pd.to_numeric(h.rating)
            assert h.rating.isin(range(1,6)).all(),"Invalid ratings"
            for m,g in df.groupby("method"):
                st.subheader(m)
                metrics=[]; hd={}; sd={}
                for sid,group in g.groupby("survey_id"):
                    real=h[h.survey_id==str(sid)].rating.to_numpy()
                    if not len(real): continue
                    pm=group.groupby("persona_id")[[f"p{i}" for i in range(1,6)]].mean()
                    hp=np.bincount(real.astype(int),minlength=6)[1:]/len(real)
                    sp=pm.mean().to_numpy()
                    metrics.append(dict(survey_id=sid,KS_similarity=ks(hp,sp),human_mean=real.mean(),synthetic_mean=sp@np.arange(1,6)))
                    hd[str(sid)]=real
                    sd[str(sid)]=pm.to_numpy()@np.arange(1,6)
                st.dataframe(metrics)
                if metrics: st.metric("Mean KS similarity",round(np.mean([x["KS_similarity"] for x in metrics]),3))
                if len(hd)>=3: st.json(benchmark(hd,sd))
                else: st.warning("At least three matched concepts required for correlation attainment.")
        except Exception as e: st.error(str(e))
with method:
    st.markdown("Based on [Maier et al., arXiv:2510.08338v3](https://arxiv.org/abs/2510.08338). SSR subtracts the minimum cosine similarity within each anchor set, normalizes and averages across sets. Defaults: epsilon=0, mapping temperature=1. Human validation uses KS similarity and 2,000 split-half comparisons. Original example anchors, text-only stimuli. No claim of replication or cross-industry validity. Synthetic subgroup results are hypotheses, not measured population behavior.")
