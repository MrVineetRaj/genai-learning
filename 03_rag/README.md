# RAG (Retrieval Augmented Generation)

> RAG is a powerful AI technique that combines the generative capabilities of Large Language Models (LLMs) with external knowledge retrieval. This approach enables AI systems to access up-to-date information beyond their training data and provide accurate, contextual responses based on specific documents or knowledge bases.

## 📚 Overview

RAG is transformative because:
- 🔍 **Real-time Knowledge**: Access current information beyond training cutoff
- 📖 **Domain Expertise**: Leverage specific documents and databases  
- ✅ **Factual Accuracy**: Ground responses in verified sources
- 🔄 **Dynamic Updates**: Update knowledge without retraining models
- 📊 **Source Attribution**: Trace answers back to specific documents

## 🏗️ RAG Architecture

```
Document → Chunking → Embeddings → Vector DB → Query → Retrieval → LLM → Response
    ↓          ↓          ↓           ↓        ↓         ↓        ↓        ↓
  PDF/Text   Splits    Vector     Qdrant   User Q   Similar   GPT-4   Grounded
  Content   Content   Encoding    Storage  Embedding  Chunks   +Docs    Answer
```

## 📋 RAG Implementation Pipeline

| Step | File | Purpose | Technology Used | Example Output |
|------|------|---------|----------------|----------------|
| **Document Loading** | `01_chapter.py` | Load and parse documents | PyPDF2, LangChain | Raw text extraction |
| **Text Chunking** | `02_chapter.py` | Split text into manageable pieces | RecursiveCharacterTextSplitter | 500-char chunks |
| **Vector Storage** | `03_chapter.py` | Convert chunks to embeddings | OpenAI Embeddings + Qdrant | Vector database |
| **Query Processing** | `04_chapter.py` | Search and generate responses | Similarity search + LLM | Contextual answers |

## 🎯 1. Document Loading (01_chapter.py)

### **Definition**: Extract and preprocess text content from various document formats.

### **Document Loading Flow**:
```
PDF File → PyPDF2 Reader → Text Extraction → Metadata Addition → Document Objects
    ↓              ↓              ↓               ↓                ↓
example.pdf   Page-by-page    Raw text    {source, page}    LangChain Docs
```

### **Key Components**:

#### **Document Loaders**:
```python
from langchain_community.document_loaders import PyPDFLoader

# PDF Loading
loader = PyPDFLoader("path/to/document.pdf")
documents = loader.load()

# Document Structure
{
    "page_content": "Extracted text content...",
    "metadata": {
        "source": "document.pdf",
        "page": 1
    }
}
```

#### **Supported Document Types**:

| Format | Loader | Use Case | Metadata Preserved |
|--------|--------|----------|-------------------|
| **PDF** | `PyPDFLoader` | Research papers, reports | Source, page number |
| **Text** | `TextLoader` | Plain text files | Source file path |
| **CSV** | `CSVLoader` | Structured data | Row number, columns |
| **Web** | `WebBaseLoader` | Online articles | URL, title |
| **Word** | `UnstructuredWordDocumentLoader` | Office documents | Source, section |

#### **Document Processing Pipeline**:
```python
def load_documents(file_path: str) -> List[Document]:
    """Load and preprocess documents"""
    
    # 1. Initialize loader
    loader = PyPDFLoader(file_path)
    
    # 2. Load documents
    documents = loader.load()
    
    # 3. Add custom metadata
    for doc in documents:
        doc.metadata.update({
            "loaded_at": datetime.now().isoformat(),
            "file_size": os.path.getsize(file_path),
            "document_type": "pdf"
        })
    
    return documents
```

### **Document Quality Considerations**:
- ✅ **Text Extraction Accuracy**: Handle complex layouts and tables
- ✅ **Metadata Preservation**: Keep source information for attribution
- ✅ **Encoding Handling**: Support various character encodings
- ✅ **Error Recovery**: Graceful handling of corrupted files

## 🎯 2. Text Chunking (02_chapter.py)

### **Definition**: Split large documents into smaller, semantically coherent chunks for efficient processing.

### **Chunking Strategy Flow**:
```
Large Document → Chunking Strategy → Overlapping Chunks → Metadata Addition
       ↓               ↓                     ↓                  ↓
   "War and      RecursiveCharacter    [Chunk1, Chunk2,    {source, chunk_id,
    Peace"       TextSplitter(500)      Chunk3...]         start_char, end_char}
```

### **Key Components**:

#### **Chunking Methods**:

| Method | Best For | Chunk Size | Overlap | Use Case |
|--------|----------|------------|---------|----------|
| **Character-based** | General text | 500-1000 chars | 50-100 chars | Most documents |
| **Sentence-based** | Narrative text | 2-5 sentences | 1 sentence | Books, articles |
| **Token-based** | LLM optimization | 200-400 tokens | 20-50 tokens | API cost control |
| **Semantic** | Technical docs | Variable | Context-aware | Code, manuals |

#### **Chunking Implementation**:
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into optimized chunks"""
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,           # Maximum chunk size
        chunk_overlap=100,        # Overlap between chunks
        length_function=len,      # How to measure chunk size
        separators=["\n\n", "\n", " ", ""]  # Split hierarchy
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Add chunk-specific metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata.update({
            "chunk_id": i,
            "chunk_size": len(chunk.page_content),
            "total_chunks": len(chunks)
        })
    
    return chunks
```

#### **Chunking Decision Tree**:
```
Document Type?
     ↓
┌─ Technical Manual ─┐    ┌─ Narrative Text ─┐    ┌─ Structured Data ─┐
│ Semantic chunking  │    │ Sentence-based   │    │ Record-based      │
│ Preserve concepts  │    │ 3-5 sentences    │    │ One record/chunk  │
│ 200-800 chars     │    │ 400-600 chars    │    │ Variable size     │
└───────────────────┘    └─────────────────┘    └──────────────────┘
```

### **Chunk Optimization Strategies**:

#### **Overlap Strategy**:
```python
# Without Overlap (Information Loss Risk)
Chunk 1: "The theory of relativity..."
Chunk 2: "...Einstein's equations show..."
                ↑ Context break

# With Overlap (Context Preservation)  
Chunk 1: "The theory of relativity states that..."
Chunk 2: "...relativity states that time dilation..."
                     ↑ Shared context
```

#### **Quality Metrics**:
```python
def evaluate_chunks(chunks: List[Document]) -> dict:
    """Evaluate chunking quality"""
    
    sizes = [len(chunk.page_content) for chunk in chunks]
    
    return {
        "total_chunks": len(chunks),
        "avg_chunk_size": sum(sizes) / len(sizes),
        "size_variance": statistics.variance(sizes),
        "empty_chunks": sum(1 for size in sizes if size < 10),
        "oversized_chunks": sum(1 for size in sizes if size > 1000)
    }
```

## 🎯 3. Vector Storage (03_chapter.py)

### **Definition**: Convert text chunks into vector embeddings and store them in a searchable vector database.

### **Vector Storage Flow**:
```
Text Chunks → OpenAI Embeddings → Vector Generation → Qdrant Storage → Index Creation
      ↓              ↓                    ↓                ↓              ↓
"Einstein's    text-embedding-ada-002   [0.1, -0.3,    Vector DB    Searchable
 theory..."        API Call              0.7, ...]      Storage       Index
```

### **Key Components**:

#### **Embedding Models**:

| Model | Dimensions | Cost | Best For | Max Tokens |
|-------|------------|------|----------|------------|
| **text-embedding-ada-002** | 1536 | Low | General purpose | 8191 |
| **text-embedding-3-small** | 1536 | Low | Cost-effective | 8191 |
| **text-embedding-3-large** | 3072 | Medium | High accuracy | 8191 |

#### **Vector Database Setup**:
```python
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

def setup_vector_store(chunks: List[Document]) -> QdrantVectorStore:
    """Initialize and populate vector store"""
    
    # 1. Initialize embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # 2. Setup Qdrant client
    client = QdrantClient(
        host="localhost", 
        port=6333,
        prefer_grpc=False
    )
    
    # 3. Create vector store
    vector_store = QdrantVectorStore(
        client=client,
        collection_name="document_chunks",
        embeddings=embeddings
    )
    
    # 4. Add documents
    vector_store.add_documents(chunks)
    
    return vector_store
```

#### **Qdrant Configuration**:
```python
# Collection Configuration
collection_config = {
    "vectors": {
        "size": 1536,           # Embedding dimensions
        "distance": "Cosine"    # Similarity metric
    },
    "optimizers_config": {
        "default_segment_number": 2
    },
    "replication_factor": 1
}
```

### **Vector Storage Architecture**:

```mermaid
graph TD
    A[Text Chunks] --> B[OpenAI Embeddings API]
    B --> C[Vector Arrays]
    C --> D[Qdrant Vector DB]
    D --> E[Collection: document_chunks]
    E --> F[Indexed Vectors + Metadata]
    G[Query Vector] --> H[Similarity Search]
    H --> E
    E --> I[Top-K Similar Chunks]
```

#### **Metadata Storage Strategy**:
```python
# Enhanced metadata for better retrieval
enhanced_metadata = {
    "source": "document.pdf",
    "page": 1,
    "chunk_id": 42,
    "content_type": "paragraph",
    "section": "Introduction",
    "keywords": ["machine learning", "neural networks"],
    "embedding_model": "text-embedding-ada-002",
    "created_at": "2024-01-15T10:30:00Z"
}
```

## 🎯 4. Query Processing (04_chapter.py)

### **Definition**: Process user queries through similarity search and generate contextual responses using retrieved documents.

### **Query Processing Flow**:
```
User Query → Query Embedding → Similarity Search → Document Retrieval → LLM Generation → Response
     ↓              ↓               ↓                   ↓                 ↓             ↓
"How does    [0.2, -0.1,     Cosine Similarity    Top 3 chunks    GPT-4 + context  Grounded
ML work?"     0.8, ...]      with vectors         about ML         processing       answer
```

### **Key Components**:

#### **Retrieval Strategies**:

| Strategy | Description | Use Case | Parameters |
|----------|-------------|----------|------------|
| **Similarity Search** | Basic vector similarity | General queries | `k=3-5` top results |
| **MMR Search** | Diversity-aware retrieval | Avoiding redundancy | `k=10, fetch_k=20` |
| **Threshold Search** | Score-based filtering | High precision needed | `score_threshold=0.8` |
| **Hybrid Search** | Combine vector + keyword | Complex queries | Vector + BM25 |

#### **Complete RAG Implementation**:
```python
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

def create_rag_chain(vector_store: QdrantVectorStore) -> RetrievalQA:
    """Create complete RAG pipeline"""
    
    # 1. Configure retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 3,                    # Number of chunks to retrieve
            "score_threshold": 0.7     # Minimum similarity score
        }
    )
    
    # 2. Initialize LLM
    llm = ChatOpenAI(
        model_name="gpt-4",
        temperature=0.1,           # Low temperature for factual responses
        max_tokens=500
    )
    
    # 3. Create RAG chain
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",        # Combine all retrieved docs
        retriever=retriever,
        return_source_documents=True
    )
    
    return rag_chain

def query_rag_system(chain: RetrievalQA, question: str) -> dict:
    """Process user query through RAG system"""
    
    response = chain({
        "query": question
    })
    
    return {
        "answer": response["result"],
        "sources": [doc.metadata for doc in response["source_documents"]],
        "retrieved_chunks": len(response["source_documents"])
    }
```

#### **Advanced Retrieval Patterns**:

##### **Multi-Query Retrieval**:
```python
def multi_query_retrieval(question: str, vector_store: QdrantVectorStore) -> List[Document]:
    """Generate multiple query variations for better retrieval"""
    
    # Generate query variations
    query_variations = [
        question,
        f"Explain {question}",
        f"What are the key concepts related to {question}?",
        f"Provide examples of {question}"
    ]
    
    all_docs = []
    for query in query_variations:
        docs = vector_store.similarity_search(query, k=2)
        all_docs.extend(docs)
    
    # Remove duplicates and return top results
    unique_docs = list({doc.page_content: doc for doc in all_docs}.values())
    return unique_docs[:5]
```

##### **Contextual Compression**:
```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

def create_compressed_retriever(vector_store: QdrantVectorStore) -> ContextualCompressionRetriever:
    """Create retriever that compresses relevant content"""
    
    base_retriever = vector_store.as_retriever(search_kwargs={"k": 6})
    
    compressor = LLMChainExtractor.from_llm(
        ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    )
    
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
```

## 🔄 Complete RAG Workflow

### **End-to-End Pipeline**:
```python
def complete_rag_pipeline(pdf_path: str, user_question: str) -> dict:
    """Complete RAG implementation from document to answer"""
    
    # Step 1: Load documents
    print("📄 Loading documents...")
    documents = load_documents(pdf_path)
    
    # Step 2: Chunk documents
    print("✂️ Chunking documents...")
    chunks = chunk_documents(documents)
    
    # Step 3: Create vector store
    print("🔢 Creating embeddings...")
    vector_store = setup_vector_store(chunks)
    
    # Step 4: Query processing
    print("🔍 Processing query...")
    rag_chain = create_rag_chain(vector_store)
    response = query_rag_system(rag_chain, user_question)
    
    return response

# Usage Example
if __name__ == "__main__":
    result = complete_rag_pipeline(
        pdf_path="research_paper.pdf",
        user_question="What are the main findings of this research?"
    )
    
    print(f"Answer: {result['answer']}")
    print(f"Sources: {result['sources']}")
```

## 📊 RAG Performance Optimization

### **Retrieval Quality Metrics**:

| Metric | Description | Good Score | Measurement |
|--------|-------------|------------|-------------|
| **Relevance** | How relevant are retrieved chunks? | >0.8 | Manual evaluation |
| **Diversity** | Are retrieved chunks diverse? | >0.6 | Cosine distance between chunks |
| **Coverage** | Does retrieval cover question aspects? | >0.7 | Topic modeling |
| **Latency** | How fast is retrieval? | <2 seconds | Response time |

### **Optimization Techniques**:

#### **Chunk Size Optimization**:
```python
def optimize_chunk_size(documents: List[Document], test_queries: List[str]) -> int:
    """Find optimal chunk size through testing"""
    
    chunk_sizes = [200, 400, 600, 800, 1000]
    best_size = 400
    best_score = 0
    
    for size in chunk_sizes:
        # Create chunks with this size
        chunks = chunk_documents_with_size(documents, size)
        vector_store = setup_vector_store(chunks)
        
        # Test retrieval quality
        avg_score = evaluate_retrieval_quality(vector_store, test_queries)
        
        if avg_score > best_score:
            best_score = avg_score
            best_size = size
    
    return best_size
```

#### **Embedding Model Comparison**:
```python
def compare_embedding_models(chunks: List[Document]) -> dict:
    """Compare different embedding models"""
    
    models = [
        "text-embedding-ada-002",
        "text-embedding-3-small", 
        "text-embedding-3-large"
    ]
    
    results = {}
    for model in models:
        # Create embeddings
        embeddings = OpenAIEmbeddings(model=model)
        vector_store = create_vector_store(chunks, embeddings)
        
        # Evaluate performance
        results[model] = {
            "retrieval_quality": evaluate_retrieval(vector_store),
            "cost_per_1k_tokens": get_model_cost(model),
            "embedding_time": measure_embedding_time(chunks, embeddings)
        }
    
    return results
```

## 🚀 Getting Started

### **Prerequisites**:
```bash
pip install langchain langchain-openai langchain-qdrant qdrant-client PyPDF2 python-dotenv
```

### **Environment Setup**:
```bash
# .env file
OPENAI_API_KEY=your_openai_api_key
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

### **Docker Setup for Qdrant**:
```bash
# Start Qdrant vector database
docker run -p 6333:6333 qdrant/qdrant
```

### **Run RAG Pipeline**:
```bash
# Step 1: Document Loading
python 01_chapter.py

# Step 2: Text Chunking  
python 02_chapter.py

# Step 3: Vector Storage
python 03_chapter.py

# Step 4: Query Processing
python 04_chapter.py
```

## 🔍 Advanced RAG Techniques

### **Hierarchical RAG**:
```python
# Multi-level document structure
document_hierarchy = {
    "document": "research_paper.pdf",
    "sections": ["abstract", "introduction", "methods", "results"],
    "chunks": ["chunk_1", "chunk_2", "..."]
}
```

### **Conversational RAG**:
```python
def conversational_rag(chat_history: List[dict], new_question: str) -> str:
    """RAG with conversation context"""
    
    # Combine chat history with new question
    context = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history])
    enhanced_query = f"Context: {context}\nQuestion: {new_question}"
    
    return rag_chain(enhanced_query)
```

## 📈 Performance Benchmarks

### **Typical Performance Metrics**:

| Operation | Time | Memory | Cost |
|-----------|------|--------|------|
| **Document Loading** | 1-5s per PDF | 10-50MB | Free |
| **Chunking** | 0.1-1s per doc | 5-20MB | Free |
| **Embedding Generation** | 1-3s per chunk | Minimal | $0.0001/1K tokens |
| **Vector Storage** | 0.1s per chunk | 500MB-2GB | Storage costs |
| **Query Processing** | 1-3s per query | Minimal | $0.01-0.03/query |

## 🔗 Related Concepts

- **Agentic RAG**: Combining RAG with agent frameworks
- **Multi-Modal RAG**: Including images and other media
- **Graph RAG**: Using knowledge graphs for retrieval
- **Streaming RAG**: Real-time document updates
- **Federated RAG**: RAG across multiple data sources

---

*This directory provides a comprehensive implementation of RAG (Retrieval Augmented Generation) from basic document loading to advanced query processing with vector databases.*