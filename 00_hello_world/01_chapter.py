from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

response = client.responses.create(
    model="gpt-4.1-nano",
    input=[
        {
            "role":"user",
            "content":"Hey, I am Vineet Raj how are you today"
        } 
    ]
)

print(response.output_text)