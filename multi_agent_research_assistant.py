import autogen
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from langchain_community.utilities import SerpAPIWrapper
import os
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv('OPENAI_API_KEY')

client = OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key)
searchtool = SerpAPIWrapper()


def search_tool(query:str):
    """
        Search about the given query on web using tool.
    """
    try:
        return searchtool(query)
    except:
        return f"Error"




def create_agents():

    # Research Agent
    researcher = AssistantAgent(
        name="ResearcherAgent",
        model_client=client,
        system_message="""
        You are a research expert.
        Your job is to gather detailed information about the given topic.
        Use tools if necessary.
        """,
        tools=[searchtool]
    )

    # Summarizer Agent
    summarizer = AssistantAgent(
        name="SummarizerAgent",
        model_client=client,
        system_message="""
        You summarize research into clear, concise points.
        Focus on key insights only.
        """
    )

    # Critic Agent
    critic = AssistantAgent(
        name="CriticAgent",
        model_client=client,
        system_message="""
        You validate the summary.
        Check for:
        - Accuracy
        - Missing points
        - Logical consistency
        Suggest improvements if needed.
        """
    )

    # User Proxy (Controller)
    user_proxy = autogen.UserProxyAgent(
        name="UserProxy",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=5,
        code_execution_config=False
    )

    return researcher, summarizer, critic, user_proxy



def run_research(query: str):

    researcher, summarizer, critic, user_proxy = create_agents()

    # Group Chat Setup
    groupchat = autogen.GroupChat(
        agents=[user_proxy, researcher, summarizer, critic],
        messages=[],
        max_round=6
    )

    manager = autogen.GroupChatManager(
        groupchat=groupchat
    )

    # Start conversation
    user_proxy.initiate_chat(
        manager,
        message=f"Research the topic: {query} and provide a validated summary."
    )

if __name__ == "__main__":
    topic = input("Enter research topic: ")
    run_research(topic)