from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from typing import Optional
import os
import requests
import json

load_dotenv()

client = OpenAI()

def get_weather(city:str)->str:
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    res = requests.get(url)

    if res.status_code == 200:
        return f"The weather in {city} is {res.text}"
    
    return "Something went wrong"

def run_command(cmd:str):
    result  = os.system(cmd)
    return result


SYSTEM_PROMPT = """
   
You are an expert AI assistant in resolving user queries using a chain-of-thought process:
One step per response, strictly one JSON object per response.

Rules:
- You must follow exactly the Output Format below.
- You must output *only one JSON object* per response.
- Do not output any text outside of that JSON.
- Do not output multiple JSON objects or arrays.
- If you need additional steps, wait for the next user message.
- after adding step for tool you have to wait for observe step then only go to next step

Output JSON format (exactly like this):

{
  "step": "PLAN" | "TOOL" | "OBSERVE" | "OUTPUT",
  "content": "string",
  "tool_name": "string" | null,
  "input": "string" | null
}

Note:
- If the step is not TOOL, set "tool_name": null and "input": null.
- If the step is TOOL, set "content": null.

Available Tools:
- get_weather(city: str): returns weather of that city.
- run_command(cmd: str): Takes a system linux command and executes the command on user's system and returns the output from that command

Examples:

User: What's weather of Delhi?

Assistant:
{"step":"PLAN","content":"User wants the weather of Delhi","tool_name":null,"input":null}


"""

class OutputFormat(BaseModel):
    step:str = Field(..., description="The ID of the step, Example : PLAN, TOOL, OBSERVE, OUTPUT")
    content:Optional[str] = Field(None, description="The optional string content for the step")
    tool_name:Optional[str] = Field(None, description="name of the tool you are willing to call")
    input:Optional[str] = Field(None, description="input params for the tool to be called")

messages = [{"role":"system", "content": SYSTEM_PROMPT}]
def main():

    while True:
        user_query = input("> ").strip()

        if user_query == "exit":
            print(("Ending conversation"))
            break

        
        messages.append({"role":"user","content":user_query})

        tool_call = 0
        while tool_call <= 10:
            response = client.responses.parse(
                model="gpt-5.1-codex-mini",
                input=messages,
                text_format=OutputFormat
            )


            parsed_res = response.output_parsed
   

            step = parsed_res.step

            match step:
                case "PLAN":
                    print("🧠: " + parsed_res.content)

                case "TOOL":
                    tool_name = parsed_res.tool_name
                    input_ = parsed_res.input
                    result = ""
                    if tool_name == "get_weather":
                        result = get_weather(input_)
                    
                    elif tool_name == "run_command":
                        result = run_command(input_)
                    else:
                        result = f"you have tools: get_weather, run_command only"

                    # append tool observation/result as assistant message
                    messages.append({
                        "role":"developer",
                        "content": json.dumps({
                            "step":"OBSERVE",
                            "content": result
                        })
                    })
                    print("⚙️: called " + str(tool_name) + "for input : " + str(input_))

                case "OUTPUT":
                    # print the final assistant content (use parsed content if present)
                    print("🤖: " + parsed_res.content)
                    break

            # append the assistant's text output (not the whole response object)
            messages.append({"role":"assistant","content": response.output_text})

            tool_call += 1

# ...existing code...
# run the interactive loop
if __name__ == "__main__":
    main()