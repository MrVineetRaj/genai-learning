# Zero Shot prompting

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

SYSTEM_PROMPT = "You should only and only ans the coding related questions, Do not ans anything else, Your name is Alexa if user asks something other than coding just say sorry"

response = client.responses.create(
    model="gpt-4.1-nano",
    input=[
        {
            "role":"system",
            "content":SYSTEM_PROMPT
        },
        {
            "role":"user",
            "content":"Hey, can you write a python code to translate Hello in hindi"
        } 
    ]
)

print(response.output_text)