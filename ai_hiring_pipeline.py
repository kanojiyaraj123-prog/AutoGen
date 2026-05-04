import os
import asyncio
import json
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination,MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv('OPENAI_API_KEY')

if not api_key:
    raise ValueError("Enter the api key")

model = OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key)


def load_resume(path="resume.json"):
    try:
        with open(path,"r") as f:
            return json.load(f)
        
    except Exception as e:
        return f"Error found as {str(e)}"
    

def match_skill(candidate_skill:dict,required_skill:dict)->list[dict]:
    score = []
    
    matched = set(s.lower() for s in candidate_skill) & set(s.lower() for s in required_skill)
    
    score.append(matched)
    
    return score


def score_candidate(candidate,required_skills):
    skill_score = match_skill(candidate['skills'],required_skills)['score']
    experience_score = candidate["experience"]
    
    total_score = (skill_score*0.6) + (experience_score*0.4)
    
    return total_score


def rank_candidate(candidates,required_skills):
    rank = []
    
    for c in candidates:
        score = score_candidate(c,required_skills)
        
        rank.append((c,score))
        
    rank.sort(key=lambda x:x[1] , reverse=True)
    
    return rank


def interview_questions():

    
    return {
        "1":"Explain your experiwnce with this skill",
        "2":"How much you know this skill",
        "3":"How much need of this job do you have."
    }
    

def evaluate_answers(answers: list):
    score = sum(len(a.split()) for a in answers) / len(answers)
    return round(score, 2)


def email_generator(name,status):
    if status=="Excellent":
        return f"Dear {name} you are selected for the next round"
    elif status=="Good":
        return f"Need imporovement {name},Very close to crack the interview"
    else:
        return f"Very poor {name}"
    
    

def save_candidate(data,filename="data.json"):
    try:
        with open(filename,"w") as f:
            f.write(data)
            f.close()
    except:
        with open(filename,"x") as f:
            f.write(data)
            f.close()
            

    return "Data Saved"



def load_candidates(filename="candidates.json"):
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except:
        return []
    
def make_offer(score, threshold=0.6):
    return "selected" if score >= threshold else "rejected"



def create_agent():
    
    sourcing_agent = AssistantAgent(
        name = "Sourcing Agent",
        model_client=model,
        tools=[load_resume,match_skill],
        system_message="You are an helpfull assistant"
    )
    
    ScreeningAgent = AssistantAgent(
        name = "Screening Agent",
        model_client=model,
        tools=[score_candidate,rank_candidate],
        system_message="You are an helpfull assistant"
    )
    
    InterviewAgent = AssistantAgent(
        name = "Interview Agent",
        model_client=model,
        tools=[interview_questions,evaluate_answers],
        system_message="You are an helpfull assistant"
    )
    
    OfferAgent = AssistantAgent(
        name = "Offer Agent",
        model_client=model,
        tools=[make_offer,load_candidates,email_generator,save_candidate],
        system_message="You are an helpfull assistant"
    )
    
    return sourcing_agent,ScreeningAgent,InterviewAgent,OfferAgent



async def main():
    
    sourcing_agent,ScreeningAgent,InterviewAgent,OfferAgent = create_agent()
    
    
    try:
        task = """
            'name':'raj',
            'experience':4+ years,
            'skill' : Data Analyst
        """
        
    except Exception as e:
        return f"Fill the requirements properly . Error : {str(e)}"
    
    
    terminate = TextMentionTermination("APPROVE")
    
    team = RoundRobinGroupChat(
        participants=[sourcing_agent,ScreeningAgent,InterviewAgent,OfferAgent],
        termination_condition=terminate,
        max_turns=8
    )
    
    try:
    
        result = await team.run_stream(task=task)
    
    except Exception as e:
        return f"Error {str(e)}"
    
    
    return result



if __name__=="__main__":
    
    asyncio.run(main())
