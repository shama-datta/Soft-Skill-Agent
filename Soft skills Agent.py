#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().run_line_magic('pip', 'install openai')


# In[2]:


from openai import OpenAI

# --- SETUP: Local Ollama ---
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL_NAME = "llama3.2:3b"

# --- CORE CALL FUNCTION ---
def call_llm(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content

# Agent 1: The Coach (Soft Skill Planner)
def coach_agent(interview_goal):
    prompt = f"Break down this interview goal into 2 actionable soft-skill exercises: {interview_goal}"
    return call_llm(
        "You are a career coach. Output ONLY a numbered list of exercises. No extra text.",
        prompt
    )

# Agent 2: The Candidate (Response Generator)
def candidate_agent(exercises):
    prompt = f"Write a short, professional interview response applying these exercises:\n{exercises}"
    return call_llm(
        "You are a job candidate practicing soft skills. Write a clear, confident response.",
        prompt
    )

# Agent 3: The Critic (Soft Skill Reviewer)
def critic_agent(response):
    prompt = f"Review this interview response. If it demonstrates strong soft skills, reply 'APPROVED'. If not, reply 'REJECTED: [reason]'.\n\nResponse: {response}"
    return call_llm(
        "You are a strict HR interviewer. Be highly critical of tone, clarity, and professionalism.",
        prompt
    )

# --- ORCHESTRATOR ---
def run_interview_practice(goal, max_retries=3):
    print(f"🎯 Interview Goal: {goal}\n")
    print("-" * 50)
    
    print("🧑‍🏫 [Coach Agent]: Planning exercises...")
    plan = coach_agent(goal)
    print(f"Exercises:\n{plan}\n")
    
    print("🎤 [Candidate Agent]: Drafting response...")
    response = candidate_agent(plan)
    print(f"Response:\n{response}\n")
    
    # Agentic Loop: Critic reviews and forces improvement
    for attempt in range(1, max_retries + 1):
        print(f"🧐 [Critic Agent]: Reviewing response (Attempt {attempt})...")
        feedback = critic_agent(response)
        
        if "APPROVED" in feedback:
            print("✅ [Critic Agent]: APPROVED! Interview prep complete.\n")
            return response
        else:
            print(f"❌ [Critic Agent]: {feedback}")
            print("🔄 [System]: Routing back to Candidate for improvement...\n")
            
            rewrite_prompt = f"Rewrite the following interview response based on this feedback:\nFeedback: {feedback}\nOriginal Response: {response}"
            response = call_llm(
                "You are a job candidate. Improve your response based on HR feedback.",
                rewrite_prompt
            )
            print(f"Revised Response:\n{response}\n")
    
    return response

# --- DEMO ---
run_interview_practice("Answering 'Tell me about yourself' with confidence and clarity")


# In[ ]:




