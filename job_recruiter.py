import os
import json
from autogen_agentchat.agents import AssistantAgent,UserProxyAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv


load_dotenv

api_key = os.getenv('OPENAI_API_KEY')

model_client = OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key,temperature=0.3)


def get_file(path="JOB/file.json"):
    with open(path,"r") as f:
        return json.load(f)
    

def score(candidate,requirements):
    score=0
    
    for skill in requirements:
        if(skill.lower() in [s.lower() for s in candidate['skill']]):
            score+=2
            
    
    score+=candidate.get("experience",0)
    
    return score


def rank(candidate,skills):
    ranked=[]
    
    for c in candidate:
        score=score(c,skills)
        ranked.append(c,score)
        
    ranked.sort(key=lambda x:x[1],reverse=True)
    return ranked


def create_agent():
    recruiter = AssistantAgent(
        name="Recruiter Agent",
        model_client=model_client,
        system_message="You are an helpful assistant"
    )
    
    evaluator = AssistantAgent(
        name="Evaluator agent",
        model_client=model_client,
        system_message="You are helpful assistant"
    )
    
    user_proxy = UserProxyAgent(
        name='User',
                human_input_mode="NEVER",
        max_consecutive_auto_reply=3
    )

    return recruiter, evaluator, user_proxy



def main():

    recruiter, evaluator, user_proxy = create_agent()

    job_description = input("Enter job description: ")

    # Step 1: Extract skills using LLM
    response = user_proxy.initiate_chat(
        recruiter,
        message=f"Extract required skills from: {job_description}"
    )

    
    skills = []
    try:
        skills = eval(response.chat_history[-1]["content"])
    except:
        print("Skill extraction failed, using fallback.")
        skills = ["Python"]

    print("\nExtracted Skills:", skills)

    # Step 2: Load resumes
    resumes = get_file()

    # Step 3: Rank candidates
    ranked = rank(resumes, skills)

    print("\nTop Candidates:\n")
    for candidate, score in ranked:
        print(f"{candidate['name']} → Score: {score}")


if __name__ == "__main__":
    main()
    