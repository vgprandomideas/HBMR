import argparse, hashlib, json, os, sqlite3, time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np
from openai import OpenAI
from engine import ssr

def main():
    p=argparse.ArgumentParser()
    p.add_argument("config"); p.add_argument("--db",default="research.sqlite")
    p.add_argument("--workers",type=int,default=4); p.add_argument("--limit",type=int,default=1000)
    args=p.parse_args()
    cfg=json.load(open(args.config))
    fingerprint=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    db=sqlite3.connect(args.db)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS observations (id TEXT PRIMARY KEY, experiment TEXT, payload TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS failures (id TEXT PRIMARY KEY, error TEXT)")
    chat=OpenAI(api_key=os.environ["CHAT_API_KEY"],base_url=cfg["chat_base"],timeout=60,max_retries=3)
    emb=OpenAI(api_key=os.environ["EMBEDDING_API_KEY"],base_url=cfg["embedding_base"],timeout=60,max_retries=3)
    def embed(t): return [x.embedding for x in emb.embeddings.create(model=cfg["embedding_model"],input=t).data]
    anchors=cfg["anchors"]
    if not anchors or any(len(a)!=5 for a in anchors): raise ValueError("Five anchors required per set")
    av=np.array(embed(sum(anchors,[]))).reshape(len(anchors),5,-1)
    def run(job):
        ident,c,persona,i=job
        try:
            response=chat.chat.completions.create(model=cfg["model"],temperature=cfg.get("temperature",.5),messages=[{"role":"system","content":"Act as a synthetic survey respondent, not an adviser. Persona: "+json.dumps(persona)},{"role":"user","content":json.dumps(c)+"\nAnswer the research question briefly in natural language without numeric ratings."}])
            t=response.choices[0].message.content
            pm=ssr(embed([t])[0],av)
            return ident,dict(concept=c,persona=persona,repeat=i,response=t,probabilities=pm.tolist(),score=float(pm@np.arange(1,6)),source="synthetic",model=cfg["model"],usage=response.usage.model_dump() if response.usage else None),None
        except Exception as e: return ident,None,type(e).__name__
    def jobs():
        n=0
        for c,persona,i in product(cfg["concepts"],cfg["personas"],range(cfg.get("repeats",2))):
            ident=hashlib.sha256(json.dumps([fingerprint,c,persona,i],sort_keys=True).encode()).hexdigest()
            if db.execute("SELECT 1 FROM observations WHERE id=?",(ident,)).fetchone(): continue
            if n>=args.limit: break
            n+=1
            yield ident,c,persona,i
    from itertools import islice
    pending=jobs()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            batch=list(islice(pending,args.workers))
            if not batch: break
            for ident,result,error in pool.map(run,batch):
                if error: db.execute("INSERT OR REPLACE INTO failures VALUES (?,?)",(ident,error))
                else:
                    db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?)",(ident,fingerprint,json.dumps(result)))
                    db.execute("DELETE FROM failures WHERE id=?",(ident,))
                db.commit()
                print(ident[:12],error or "completed",flush=True)
    db.close()
if __name__=="__main__": main()
