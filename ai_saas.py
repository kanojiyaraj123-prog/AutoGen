import os
import asyncio
from autogen_agentchat.agents import AssistantAgent,UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from dotenv import load_dotenv


load_dotenv()


api_key = os.getenv('OPENAI_API_KEY')

model = OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key,temperature=0.3)



def authentication(id:str,password):
    users= {"admin":"1233","user":"pass"}
    
    if users.get(id) == password:
        return {"Status":"success","user":id}
    else:
        return {"status":"Failed"}
    

#Token generator
import uuid

def generate_token(user:str):
    return f"{user}_{uuid.uuid4()}"


def handle_api(endpt:str,payload:str):
    return {
        "endpoint":endpt,
        "payload":payload,
        "status":"processed"
    }
    

task_score =[]

def task_creation(task_data:dict):
    task_data['id']=len(task_score) + 1
    task_score.append(task_data)
    
    return task_data


def get_task():
    return task_score


def update_task(task_id: int, updates: dict):
    for task in task_store:
        if task["id"] == task_id:
            task.update(updates)
            return task
    return {"error": "Task not found"}


def delete_task(task_id: int):
    global task_store
    task_store = [t for t in task_store if t["id"] != task_id]
    return "Deleted"


import json

def save_db(data, filename="db.json"):
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)
    return "Saved"


def load_db(filename="db.json"):
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except:
        return []
    

import datetime

def log_event(event: str):
    log = f"{datetime.datetime.now()} - {event}"
    print(log)
    return log


request_count = {}

def check_rate_limit(user: str, limit=5):
    request_count[user] = request_count.get(user, 0) + 1
    return request_count[user] <= limit


def calculate_bill(usage_units: int, price_per_unit=0.01):
    return round(usage_units * price_per_unit, 2)


def send_notification(user: str, message: str):
    return f"Notification sent to {user}: {message}"


def upload_file(filename: str, content: str):
    with open(filename, "w") as f:
        f.write(content)
    return "File uploaded"


def system_health():
    return {"status": "running"}



def create_agents():
    
    service_agent = AssistantAgent(
        name="Service Agent",
        model_client=model,
        tools=[authentication,generate_token,handle_api],
        system_message="You are an helpful assistant"
    )
    
    TaskManager = AssistantAgent(
        name="Task Manager Agent",
        model_client=model,
        tools=[task_creation,get_task,update_task,delete_task],
        system_message="You are an helpful assistant"
    )
    
    ResponseAgent = AssistantAgent(
        name="Response Agent",
        model_client=model,
        tools=[save_db,load_db,log_event,check_rate_limit,calculate_bill,send_notification,upload_file,system_health],
        system_message="You are an helpful assistant"
    )
    
    return service_agent,TaskManager,ResponseAgent
    
    
    
async def main():
    
    service_agent,TaskManager,ResponseAgent = create_agents()
    
    
    terminate = TextMentionTermination('APPROVE')
    
    task = """
    User: admin
    Password: 1234

    Create a task:
    - Title: Build AI system
    - Priority: High

    Then process billing and notify user.
    """

    
    team = RoundRobinGroupChat(
        participants=[service_agent,TaskManager,ResponseAgent],
        termination_condition=terminate,
        max_turns=6
    )
    
    
    result = await team.run_stream(task=task)
    
    save_db()
    
    print(result)
    
    
    
if __name__=="__main__":
    
    asyncio.run(main())