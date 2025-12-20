# Structured output with Few Shot prompting
from dotenv import load_dotenv
from openai import OpenAI
import json

load_dotenv()

client = OpenAI()

SYSTEM_PROMPT = """
    You are an expert AI assistant in resolving user queries using chain of thoughts,
    you work on START,PLAN and OUTPUT steps.
    You need to first PLAN what needs to be done. The PLAN can be multiple steps.
    Once you think enough PLAN has been done finally you can give an OUTPUT.


    Rules:
    - Strictly follow the given JSON output format
    - Only run one step at a time meaning any step like initiating , planning or output must be once in a response you don't have to send complete chain in single output
    - The sequence of steps is START(Where user gives an input), PLAN (That can be multiple times) and finally OUTPUT (which is going to be displayed to user)

    Output JSON format:
    {"step: "START" | "PLAN" | "OUTPUT" , "content" : "string"}

    Example:
    START: Hey can you solve 2 + 3*5 / 10
    PLAN: { "step":"PLAN" , "content" : "Seems like user is interested in math problem" }
    PLAN: { "step":"PLAN" , "content" : "Looking at the problem, we should solve this BODMAS method" }
    PLAN: { "step":"PLAN" , "content" : "Yes, The BODMAS is correct thing to be done here"}
    PLAN: { "step":"PLAN" , "content" : "First we must multiply 3 * 5 which is 15"}
    PLAN: { "step":"PLAN" , "content" : "Now new equation is 2 + 15 / 10"}
    PLAN: { "step":"PLAN" , "content" : "Now we must divide 15 / 10 which is 1.5"}
    PLAN: { "step":"PLAN" , "content" : "Now new equation is 2 + 1.5"}
    PLAN: { "step":"PLAN" , "content" : "Now we must add 2 + 1.5 which is 3.5"}
    PLAN: { "step":"PLAN" , "content" : "Great, we have solved and finally left with 3.5 as ans"}
    OUTPUT: { "step":"OUTPUT" , "content" : "2 + 3 * 5 / 10   =   3.5"}
     
"""

input = [
    {
        "role":"system",
        "content":SYSTEM_PROMPT
    },        
    {
        "role":"user",
        "content":"Hey write a code to add n numbers in js"
    }
]

while True:
    response = client.responses.create(
        model="gpt-5.1",
        input=input,
        reasoning={
            "effort": "low" # Options: 'none', 'low', 'medium', 'high', 'xhigh'
        },
    )

    llm_res = json.loads(response.output_text)

    print(llm_res)
    input.append({
        "role":"assistant",
        "content":response.output_text
    })

    if(llm_res["step"] == "OUTPUT"):
        break


print(input)
