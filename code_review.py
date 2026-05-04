import os
from autogen_agentchat.agents import AssistantAgent,UserProxyAgent
import autogen
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv('OPENAI_API_KEY')
model_client = OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key)


def read_file():
    with open("file.py",'r') as f:
        return f.read()


def create_agents():
    reviewer = AssistantAgent(
        name='Reviewer',
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    bug_finder = AssistantAgent(
        name='Bug Finder',
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    optimizer = AssistantAgent(
        name='Optimizer',
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    user_proxy = UserProxyAgent(
        name='User',
        input_func=input,
        max_consecutive_auto_reply =5,
    )
    
    return reviewer,bug_finder,optimizer,user_proxy


def main():
    reviewer,bug_finder,optimizer,user_proxy = create_agents()
    
    code = read_file()
    
    group_chat = autogen.GroupChat(
        agents=[reviewer,bug_finder,optimizer,user_proxy],
        messages=[],
        max_round=5
    )
    
    manager = autogen.GroupChatManager(
        groupchat=group_chat
    )
    
    user_proxy.run_stream(
        manager
    )
    

if __name__=="__main__":
    main()
    