# Indexing
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
import os

load_dotenv()

file_path = Path(__file__).parent /  "../src/self-discipline-in-10-days.pdf"

# Load this file in the program
loader = PyPDFLoader(file_path)
docs = loader.load()


# Chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=200)
chunks = text_splitter.split_documents(documents = docs)



# Embedding
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    # With the `text-embedding-3` class
    # of models, you can specify the size
    # of the embeddings you want returned.
    # dimensions=1024
)


qdrant = QdrantVectorStore.from_documents(
    docs,
    embedding=embedding_model,
    url=f'http://localhost:6333',
    api_key=os.environ("QDRANT_API_KEY"),
    collection_name="learning_genai",
)

print("Indexing of the pdf is done")