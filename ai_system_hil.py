import os
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv('OPENAI_API_KEY')

if not api_key:
    raise ValueError("Enter the api key in the environment")

model =OpenAIChatCompletionClient(
    model="gpt-4o",
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

# -------------------- TOOLS --------------------

def execute_task(task: str):
    return f"Executed task: {task}"


def evaluate_output(output: str):
    score = len(output.split()) / 10
    return {
        "score": round(score, 2),
        "feedback": "Too short" if score < 5 else "Good"
    }


def feedback(output: str) -> list:
    issues = []

    if len(output) <= 50:
        issues.append("Output is too short")

    if "error" in output.lower() or "problem" in output.lower():
        issues.append("Error detected in output")

    if not issues:
        issues.append("No issues")

    return issues


def suggestions(feedback_list: list) -> list:
    suggest = []

    for issue in feedback_list:
        if "short" in issue.lower():
            suggest.append("Add more explanation")
        elif "error" in issue.lower() or "problem" in issue.lower():
            suggest.append("Fix the error")
        else:
            suggest.append("No suggestion needed")

    return suggest


def track_performance(history: list):
    if not history:
        return 0

    avg_score = sum(h["score"] for h in history if isinstance(h, dict) and "score" in h) / len(history)
    return round(avg_score, 2)


def should_retry(score: float, threshold: float = 5) -> bool:
    return score < threshold


def update_strategy(suggestions: list):
    return f"Strategy updated based on: {', '.join(suggestions)}"


# -------------------- AGENTS --------------------

def create_agent():

    ExecutorAgent = AssistantAgent(
        name="Executor_Agent",
        model_client=model,
        tools=[execute_task],
        system_message="""You are an expert task execution agent.

- Execute tasks with clarity, correctness, and completeness.
- Provide structured and detailed responses.
- Do NOT evaluate your own output."""
    )

    CriticAgent = AssistantAgent(
        name="Critic_Agent",
        model_client=model,
        tools=[feedback, suggestions],
        system_message="""You are a strict evaluation agent.

- Score from 1 to 10.
- Identify issues clearly.
- Provide actionable feedback.

Format:
Score: <number>
Issues:
- ...
Feedback:
- ..."""
    )

    ImproverAgent = AssistantAgent(
        name="Improvement_Agent",
        model_client=model,
        tools=[track_performance, should_retry, update_strategy],
        system_message="""You refine outputs.

- If score ≥ 8 → return ONLY: APPROVE
- Else improve the response.

Do NOT include scoring."""
    )

    return ExecutorAgent, CriticAgent, ImproverAgent


# -------------------- MAIN --------------------

async def main():

    ExecutorAgent, CriticAgent, ImproverAgent = create_agent()

    terminate = MaxMessageTermination(6)

    team = RoundRobinGroupChat(
        participants=[ExecutorAgent, CriticAgent, ImproverAgent],
        termination_condition=terminate,
        max_turns=7
    )

    task = "Best AI model in the world"

    try:
        async for message in team.run_stream(task=task):
            print(message)

    except Exception as e:
        print(f"Error occurred: {str(e)}")


if __name__ == "__main__":
    asyncio.run(main())