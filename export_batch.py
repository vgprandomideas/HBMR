import sqlite3,json,argparse,csv
p=argparse.ArgumentParser();p.add_argument("--db",default="research.sqlite");p.add_argument("--out",default="observations.csv");p.add_argument("--experiment",required=True);a=p.parse_args()
db=sqlite3.connect(a.db)
with open(a.out,"w",newline="",encoding="utf8") as f:
    w=csv.writer(f);w.writerow(["survey_id","persona_id","repeat","method","response","p1","p2","p3","p4","p5","score"])
    for (payload,) in db.execute("SELECT payload FROM observations WHERE experiment=?",(a.experiment,)):
        r=json.loads(payload);w.writerow([r["concept"]["survey_id"],r["persona"]["persona_id"],r["repeat"],"SSR",r["response"],*r["probabilities"],r["score"]])
