from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()


openai_client = OpenAI()

# Embedding
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
)

vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embedding_model,
    url=f'http://localhost:6333',
    api_key=os.environ["QDRANT_API_KEY"],
    collection_name="learning_genai"
)



def process_query(query:str)->str:
    search_results = vector_db.similarity_search(query=query)


    context = "\n\n\n".join([f"Page Content: {result.page_content}\nPage number: {result.metadata['page_label']}\nFile Location: {result.metadata['source']}" for result in search_results])
    
    SYSTEM_PROMPT = f"""
        You are a helpful AI assistant who answers user query based on the available context  retrieved from a PDF file along with page_contents and page_number.

        You should only ans the user based on the following context and navigate the user to open the right page number to know more


        Context
        {context}
"""
    res = openai_client.responses.create(
        model="gpt-5.1",
        input=[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":query}
        ]
    )

    return res.output_text
    # print(f"🤖 : {res.output_text}")