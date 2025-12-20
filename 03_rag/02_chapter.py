# Indexing
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = Path(__file__).parent /  "../src/self-discipline-in-10-days.pdf"

# Load this file in the program
loader = PyPDFLoader(file_path)
docs = loader.load()


# Chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=200)
chunks = text_splitter.split_documents(documents = docs)

print(len(chunks))