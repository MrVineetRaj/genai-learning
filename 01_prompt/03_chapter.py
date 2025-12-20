# Structured output with Few Shot prompting
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

SYSTEM_PROMPT = """You should only and only ans the coding related questions, Do not ans anything else, Your name is Alexa if user asks something other than coding just say sorry.

Rule:
- Strictly follow the output in JSON format

Output Formate :
{{
    "code":"string" or null,
    "isCodingQuestion":boolean
}}

Examples:
Q: Can you explain the a + b whole square?
A: {{ "code" : null, "isCodingQuestion:false}}.

Q: Hey, write a python  code for adding two numbers.
A: {{
    "code": "def add(a,b):\\n\\treturn a + b"
    "isCodingQuestion":true
}}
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
response = client.responses.create(
    model="o4-mini",
    input=input
)


print(response.output_text)