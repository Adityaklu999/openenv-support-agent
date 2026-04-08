
import os, json, random
from openai import OpenAI
from env.environment import SupportEnv

random.seed(42)

API_BASE_URL = os.getenv("API_BASE_URL","https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME","gpt-4o-mini")
HF_TOKEN = os.getenv("HF_TOKEN")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

tickets = json.load(open("data/tickets.json"))
env = SupportEnv(tickets)

def agent(state):
    t = state["ticket"]
    prompt = f"""
You are expert support AI.

Ticket: {t['text']}
Sentiment: {t.get('sentiment')}

Return JSON with category, priority, response.
"""
    res = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role":"user","content":prompt}],
        temperature=0.2
    )
    content = res.choices[0].message.content
    try:
        return json.loads(content)
    except:
        return {"category":"general","priority":"low","response":content}

print("START")

total=0
for i in range(5):
    s=env.reset()
    print("STEP",i+1,"STATE:",s)
    a=agent(s)
    print("STEP",i+1,"ACTION:",a)
    s,r,_,_=env.step(a)
    print("STEP",i+1,"REWARD:",r)
    total+=r

print("END")
print("FINAL SCORE:", total/5)
