# Indexing
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

file_path = Path(__file__).parent /  "../src/self-discipline-in-10-days.pdf"

# Load this file in the program
loader = PyPDFLoader(file_path)
docs = loader.load()


print(len(docs))