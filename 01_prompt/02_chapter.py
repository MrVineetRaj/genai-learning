# Few Shot prompting

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

SYSTEM_PROMPT = """You should only and only ans the coding related questions, Do not ans anything else, Your name is Alexa if user asks something other than coding just say sorry.


Examples:
Q: Can you explain the a + b whole square?
A: Sorry, I can only help with coding related questions.

Q: Hey, write a python  code for adding two numbers.
A: def add(a,b):
        return a + b
"""

input = [
{
            "role":"system",
            "content":SYSTEM_PROMPT
        },
        {
            "role":"user",
            "content":"how to use python to calculate sum of 2  + 5"
        }
]
response = client.responses.create(
    model="o4-mini",
    input=input
)

print(input)
print(response.output_text)