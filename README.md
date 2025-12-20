# GenAI Python - Comprehensive Generative AI Development

A complete hands-on learning repository for building production-ready Generative AI applications using Python. This repository provides practical implementations, real-world examples, and progressive learning modules covering prompt engineering, agentic AI, RAG systems, multimodal AI, and advanced memory management.

## 📚 Repository Overview

This repository is structured as a progressive learning journey through GenerativeAI development, from basic concepts to advanced production systems. Each module builds upon previous knowledge and includes working code examples.

**🎯 Target Audience**: AI Engineers, Python Developers, ML Practitioners, and anyone building practical GenAI applications.

**⚡ Key Features**:
- 🏗️ **Hands-on Code**: Real working implementations
- 📖 **Progressive Learning**: From basics to advanced concepts
- 🔧 **Production Patterns**: Best practices and real-world patterns
- 🧪 **Working Examples**: Immediately runnable code
- 📈 **Practical Projects**: Real applications like Todo App

## 📋 Content Index

| Directory | Topic | Description | Key Technologies | Complexity |
|-----------|-------|-------------|------------------|------------|
| **[00_hello_world](./00_hello_world/)** | Getting Started | Basic OpenAI API integration and setup | OpenAI API | ⭐ |
| **[01_prompt](./01_prompt/)** | Prompt Engineering | Zero-shot, few-shot, structured output, chain-of-thought | OpenAI, Pydantic | ⭐⭐ |
| **[02_agentic_ai](./02_agentic_ai/)** | Agentic AI Systems | Tool calling, function execution, step-by-step reasoning | OpenAI Functions, Tools | ⭐⭐⭐ |
| **[03_rag](./03_rag/)** | RAG Implementation | Document loading, chunking, vector search, context retrieval | LangChain, Qdrant, OpenAI Embeddings | ⭐⭐⭐ |
| **[04_async_rag](./04_async_rag/)** | Async RAG Systems | Queue-based processing, worker systems, async RAG | Queue Workers, Async Processing | ⭐⭐⭐⭐ |
| **[05_image](./05_image/)** | Vision AI | Multimodal AI, image analysis, vision-language integration | GPT-4 Vision, Multimodal APIs | ⭐⭐⭐ |
| **[07_checkpointing](./07_checkpointing/)** | State Management | Workflow state persistence, checkpointing systems | State Management, LangGraph | ⭐⭐⭐⭐ |
| **[08_memory_layer](./08_memory_layer/)** | AI Memory Systems | Short-term, long-term memory, persistent context | Memory Management, Context Systems | ⭐⭐⭐⭐⭐ |
| **[todo_app](./todo_app/)** | Practical Project | Complete AI-powered todo application | Full-stack AI Integration | ⭐⭐⭐ |

## 🚀 Getting Started

### Prerequisites
```bash
# Python 3.8+
python --version

# Install dependencies
pip install openai python-dotenv langchain langchain-qdrant langchain-openai pydantic
```

### Environment Setup
```bash
# Clone and setup
git clone <repository-url>
cd genai-python

# Create environment file
cp .env.example .env
# Add your OpenAI API key: OPENAI_API_KEY=your_key_here
```

### Quick Start
```python
# Start with hello world
cd 00_hello_world
python 01_chapter.py
```

## 🏗️ Learning Path Architecture

```
GenAI Python Learning Journey
│
├── 🌟 Hello World           ── Basic API Integration
├── 🎨 Prompt Engineering    ── Advanced Prompting Techniques  
├── 🤖 Agentic AI            ── Tool-calling & Reasoning
├── 📚 RAG Systems           ── Document Retrieval & Context
├── ⚡ Async RAG             ── Scalable Processing
├── 👁️ Vision AI             ── Multimodal Capabilities
├── 💾 Checkpointing         ── State Persistence
├── 🧠 Memory Layer          ── Intelligent Context
└── 📋 Todo App              ── Complete Application
```

## 📖 Progressive Learning Path

### **🟢 Foundation Level** (Start Here)
1. **[Hello World](./00_hello_world/)** - Basic OpenAI API usage
   ```python
   # Simple chat completion
   client = OpenAI()
   response = client.responses.create(...)
   ```

2. **[Prompt Engineering](./01_prompt/)** - Master prompting techniques
   - Zero-shot prompting
   - Few-shot prompting  
   - Structured output with Pydantic
   - Chain-of-thought reasoning

### **🟡 Intermediate Level**
3. **[Agentic AI](./02_agentic_ai/)** - Build reasoning agents
   ```python
   # Step-by-step reasoning with tools
   {"step": "PLAN|TOOL|OBSERVE|OUTPUT", "content": "...", "tool_name": "..."}
   ```

4. **[RAG Systems](./03_rag/)** - Document-based AI
   - PDF loading and chunking
   - Vector embeddings with Qdrant
   - Context-aware responses

5. **[Vision AI](./05_image/)** - Multimodal capabilities
   ```python
   # Image analysis
   response = client.responses.create(
       model="gpt-4.1-mini",
       input=[{"type": "input_image", "image_url": "..."}]
   )
   ```

### **🔴 Advanced Level**
6. **[Async RAG](./04_async_rag/)** - Scalable processing
   - Queue-based workers
   - Async document processing

7. **[Checkpointing](./07_checkpointing/)** - State persistence
   - Workflow state management
   - Recovery systems

8. **[Memory Layer](./08_memory_layer/)** - Intelligent context
   - Short-term memory (STM)
   - Long-term memory (LTM)
   - Persistent user context

9. **[Todo App](./todo_app/)** - Complete application
   - AI-powered task management
   - Full-stack integration

## 🎯 Key Implementation Patterns

### **1. Prompt Engineering Patterns**
```python
# Zero-shot
SYSTEM_PROMPT = "You are a helpful assistant..."

# Few-shot with examples
SYSTEM_PROMPT = """
Examples:
Q: What's 2+2?
A: 2+2 equals 4.
"""

# Structured output
class OutputFormat(BaseModel):
    answer: str
    confidence: float
```

### **2. Agentic AI Patterns**
```python
# Step-by-step reasoning
match step:
    case "PLAN": # Think about the problem
    case "TOOL": # Use external tools  
    case "OBSERVE": # Process tool results
    case "OUTPUT": # Provide final answer
```

### **3. RAG Implementation Pattern**
```python
# Standard RAG flow
docs = loader.load()                    # Load documents
chunks = text_splitter.split_documents(docs)  # Chunk
vector_db = QdrantVectorStore.from_documents(chunks)  # Store
results = vector_db.similarity_search(query)  # Retrieve
context = format_context(results)      # Format
response = llm.invoke(context + query)  # Generate
```

### **4. Memory Management Pattern**
```python
# Memory-aware AI
search_memory = mem_client.search(user_id, query)
context = format_memories(search_memory)
response = llm.invoke(context + query)
mem_client.add(user_id, conversation)
```

## 🔧 Technology Stack

### **Core Technologies**
- **OpenAI API**: Primary LLM service
- **LangChain**: Document processing and RAG
- **Qdrant**: Vector database for embeddings
- **Pydantic**: Structured output validation

### **Key Libraries**
```python
# Core AI
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

# Document Processing
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Structured Output
from pydantic import BaseModel, Field
```

### **External Services**
- **Weather API**: `wttr.in` for weather data
- **System Commands**: OS integration for tool calling
- **File Processing**: PDF document handling

## 🧪 Running Examples

### **Basic Usage**
```bash
# Hello World
cd 00_hello_world && python 01_chapter.py

# Prompt Engineering
cd 01_prompt && python 01_chapter.py  # Zero-shot
cd 01_prompt && python 04_chapter.py  # Chain-of-thought

# Agentic AI
cd 02_agentic_ai && python 01_chapter.py  # Basic agent
cd 02_agentic_ai && python 02_chapter.py  # Advanced agent

# RAG System
cd 03_rag && python 04_chapter.py  # Complete RAG

# Vision AI
cd 05_image && python main.py  # Image analysis
```

### **Interactive Examples**
Most examples include interactive prompts:
```bash
> What's the weather in Delhi?
🧠: User wants the weather of Delhi
🤖: The weather in Delhi is Clear +25°C
```

## 🎨 Real-World Applications

### **1. Intelligent Assistant**
- **Location**: `02_agentic_ai/02_chapter.py`
- **Features**: Weather lookup, system commands, step-by-step reasoning

### **2. Document Q&A System**  
- **Location**: `03_rag/04_chapter.py`
- **Features**: PDF analysis, context-aware responses, page references

### **3. Vision Analysis**
- **Location**: `05_image/main.py`  
- **Features**: Image understanding, multimodal conversations

### **4. Memory-Powered Chat**
- **Location**: `08_memory_layer/main.py`
- **Features**: Persistent context, user memory, personalized responses

### **5. AI Todo Application**
- **Location**: `todo_app/`
- **Features**: Complete AI-powered task management

## 🚀 Next Steps

1. **Start with basics**: Run `00_hello_world/01_chapter.py`
2. **Learn prompting**: Work through all `01_prompt/` examples
3. **Build agents**: Implement `02_agentic_ai/` patterns
4. **Add RAG**: Create document-based AI with `03_rag/`
5. **Go multimodal**: Explore `05_image/` capabilities
6. **Scale up**: Implement async patterns from `04_async_rag/`
7. **Add persistence**: Use `07_checkpointing/` and `08_memory_layer/`
8. **Build projects**: Create your own AI applications

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **OpenAI**: For powerful language models and APIs
- **LangChain**: For excellent document processing tools
- **Qdrant**: For vector database capabilities

---

**⚡ Start building practical AI applications today!**

*This repository demonstrates real, working GenAI implementations that you can use as building blocks for your own projects.*