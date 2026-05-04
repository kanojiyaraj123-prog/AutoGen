import os
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv('OPENAI_API_KEY')

if not api_key:
    raise ValueError("API key not found")


# ✅ FIXED MODEL CONFIG (OpenRouter compatible)
model_client = OpenAIChatCompletionClient(
    model="openai/gpt-4o",
    api_key=api_key,
    temperature=0,
    base_url="https://openrouter.ai/api/v1",
    model_info={
        "vision": True,
        "function_calling": True,
        "json_output": True,
        "family": "gpt-4o"
    }
)


# ---------------- FAQ DATA ----------------
FAQS = {
    "refund policy": "You can request a refund within 7 days of purchase.",
    "order status": "You can track your order using the tracking ID sent to your email.",
    "delivery time": "Delivery usually takes 3-5 business days.",
    "cancel order": "You can cancel your order within 24 hours of placing it."
}


# ---------------- FAQ FUNCTION ----------------
def faq_ans(query: str):
    query = query.lower()

    for key in FAQS:
        if key in query:
            return FAQS[key]

    return None   # ✅ FIXED


# ---------------- AGENT ----------------
def create_agent():
    support_agent = AssistantAgent(
        name='Support_Agent',
        model_client=model_client,
        description='Answer the FAQs properly',
        system_message="""
You are a professional customer support assistant.

Rules:
1. First try to answer using FAQ data.
2. If FAQ not found, generate a helpful response.
3. Keep answers short and clear.
4. Be polite and professional.
"""
    )

    user_proxy = UserProxyAgent(
        name='User',
        input_func=input
    )

    return support_agent, user_proxy


# ---------------- HANDLER ----------------
def handle_query(query: str):
    faq_response = faq_ans(query)

    if faq_response:
        return f"[FAQ Answer]\n{faq_response}"

    return None


# ---------------- MAIN ----------------
async def main():
    support_agent, user_proxy = create_agent()

    print("AI Customer Support Bot (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Exiting chatbot...")
            break

        faq_answer = handle_query(user_input)

        if faq_answer:
            print("\nBot:", faq_answer, "\n")
        else:
            # ✅ FIX: capture response
            response = await user_proxy.run(
                task=user_input
            )
            print("\nBot:", response.messages[-1].content, "\n")


if __name__ == "__main__":
    asyncio.run(main())