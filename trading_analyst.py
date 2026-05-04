import os
import asyncio
import random
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

model_client = OpenAIChatCompletionClient(model="gpt-4o",api_key=api_key,temperature=0)


def generate_market_data(days=30):
    prices = []
    price = 100

    for _ in range(days):
        change = random.uniform(-2, 2)
        price += change
        prices.append(round(price, 2))

    return prices



def moving_average(prices, window=5):
    if len(prices) < window:
        return None
    return sum(prices[-window:]) / window


def calculate_trend(prices):
    return "UPTREND" if prices[-1] > prices[0] else "DOWNTREND"



def create_agents():
    
    market_analyst = AssistantAgent(
        name="Market Assistant",
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    risk_manager = AssistantAgent(
        name="Risk Manager",
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    Decision_agent = AssistantAgent(
        name="Decision Assistant",
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    
    return market_analyst,risk_manager,Decision_agent



async def main():
    market_analyst,risk_manager,Decision_agent = create_agents()
    
    prices = generate_market_data()
    
    ma = moving_average(prices)
    
    trend = calculate_trend(prices)
    
    context = f"""
    prices = {prices},
    moving_average = {ma},
    trend = {trend}"""
    
    terminate = TextMentionTermination("APPROVE")
    
    task = f"Predict the market on the basis of {context}"
    
    team = RoundRobinGroupChat(
        participants=[market_analyst,risk_manager,Decision_agent],
        termination_condition=terminate,
        max_turns=8
    )
    
    result = await team.run_stream(task=task)
    
    print(result)
    
    

if __name__=="__main__":
    asyncio.run(main())