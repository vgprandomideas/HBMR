import json, pathlib, itertools
sectors=["Banking","Manufacturing","FMCG","Technology","Healthcare","Government","Retail","Agriculture","Capital markets","Education","Insurance","Private credit","Logistics","Real estate","Energy","Telecommunications","Automotive","Construction","Hospitality","Tourism","Pharmaceuticals","Biotechnology","Mining","Chemicals","Textiles","Food processing","Media","Entertainment","Professional services","Legal services","Accounting","Transportation","Aviation","Maritime","Renewable energy","Utilities","E-commerce","Nonprofits","Consumer electronics","Defense manufacturing"]
roles=["customer","employee","management","supplier","regulator","investor"]
out=pathlib.Path("experiments");out.mkdir(exist_ok=True)
for sector in sectors:
    for role in roles:
        concepts=[{"survey_id":str(i),"industry":sector,"stakeholder":role,"stimulus":s,"question":"How willing would you be to support this change?"} for i,s in enumerate(["Introduce AI-assisted workflows with human oversight","Increase transparency of pricing and performance","Introduce stricter data privacy controls","Retain existing processes without major changes"])]
        personas=[dict(persona_id=str(i),stakeholder=role,age=age,financial_security=income,location=location) for i,(age,income,location) in enumerate(itertools.product([25,40,60],["constrained","stable","secure"],["urban","rural"]))]
        anchors=[[f"I {x} support this change." for x in ["would definitely not","probably would not","might or might not","probably would","would definitely"]],[f"My willingness to support this is {x}." for x in ["absent","low","uncertain","high","very high"]]]
        cfg=dict(chat_base="https://api.openai.com/v1",embedding_base="https://api.openai.com/v1",model="gpt-4o",embedding_model="text-embedding-3-small",concepts=concepts,personas=personas,anchors=anchors,repeats=2)
        (out/(sector.lower().replace(" ","_")+"_"+role+".json")).write_text(json.dumps(cfg,indent=2))
print("Generated 240 exploratory configurations; not empirical findings.")
