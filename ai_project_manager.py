import os
from autogen_agentchat.agents import AssistantAgent,UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
import asyncio
from dotenv import load_dotenv


load_dotenv()


api_key = os.getenv('OPENAI_API_KEY')

if not api_key:
    raise ValueError("Enter the api key")

model_client = OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key)


def execute_code(code:str)->str:
    try:
        prop_code = {}
        exec(code,prop_code)
        
        return "Code executed successfully"
    
    except Exception as e:
        return f"Error raised {str(e)}"
    

def write_code(file:str,content:str):
    try:
        with open(file,"w") as f:
            f.write(content)
            
            return f"File created successfully {file}."
        
    except Exception as e:
        return f"Error found as {str(e)}"
    



def create_agents():
    manager = AssistantAgent(
        name='Manager Agent',
        model_client=model_client,
        description="To manage the given project",
        system_message="You are an helpful assistant"
    )
    
    developer = AssistantAgent(
        name="Developer Agent",
        model_client=model_client,
        tools=[write_code],
        system_message="You are an helpful assistant",
    )
    
    Tester = AssistantAgent(
        name="Tester Agent",
        model_client=model_client,
        tools=[execute_code],
        system_message="You are an helpful assistant"
    )
    
    Reviewer = AssistantAgent(
        name='Reviewer Agent',
        model_client=model_client,
        system_message="You are an helpful assistant . End with 'APPROVE' if the project is complete."
    )
    
    user = UserProxyAgent(
        name='User',
        input_func=input
    )
    
    return manager,developer,Tester,Reviewer,user
    



async def main():
    manager,developer,Tester,Reviewer,user = create_agents()
    
    
    termination = TextMentionTermination('APPROVE')
    
    team = RoundRobinGroupChat(
        participants=[manager,developer,Tester,Reviewer,user],
        termination_condition=termination,
        max_turns=5
    )
    
    result = await team.run(task="Build a calculator")
    
    return result


if __name__=="__main__":
    asyncio.run(main())