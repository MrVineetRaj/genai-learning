from dotenv import load_dotenv
from mem0 import Memory
import os
from openai import OpenAI

load_dotenv()

client = OpenAI()
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
QDRANT_API_KEY = os.environ["QDRANT_API_KEY"]



config = {
    "embedder":{
        "provider":"openai",
        "config":{
            "api_key":OPENAI_API_KEY,
            "model":"text-embedding-3-small"
        }
    },   
    "llm": {
        "provider": "openai",
        "config": {
            "api_key":OPENAI_API_KEY,
            "model": "gpt-4.1-mini"
        },
    }, 
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "url": "http://localhost:6333",  # Use URL instead of host/port/https
            "api_key": QDRANT_API_KEY,
            
        },
    },
}


mem_client = Memory.from_config(config)



while True:
    user_query = input("> ")

    search_memory = mem_client.search(user_id="vineet_raj",query=user_query)

    memories = [
        f"ID: {mem.get('id')}\nMemory: {mem.get('memory')}" for mem in search_memory.get("results")
    ]

    print("Found memories",memories)

    SYSTEM_PROMPT = f"""
        Here is the context about the user:
        {"____".join(memories)}
        """
    
    res = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role":"system",
                "content":SYSTEM_PROMPT
            },
            {
                "role":"user",
                "content":user_query
            }
        ]
    )





    ai_resp  = res.output_text
    print(f"AI : {ai_resp}")
    mem_client.add(
        user_id="vineet_raj",
        messages=[
            {
                "role":"user",
                "content":user_query
            },
            {
                "role":"assistant",
                "content":ai_resp
            },
        ]
    )
    print("Memory has been saved")