
from env.environment import SupportEnv
import json

tickets=json.load(open("data/tickets.json"))
env=SupportEnv(tickets)

state=env.reset()
print("Demo Ticket:", state["ticket"]["text"])
