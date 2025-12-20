# Prompt Engineering

> Prompt engineering is the practice of designing and optimizing text inputs (prompts) to get the best possible outputs from Large Language Models (LLMs). This directory contains implementations of various prompting techniques that form the foundation of effective AI interactions.

## 📚 Overview

Prompt engineering is crucial because:
- It directly affects the quality and relevance of AI responses
- It helps control the behavior and output format of LLMs
- It enables complex reasoning and task completion
- It reduces the need for model fine-tuning

## 🏗️ Prompting Architecture

```
User Input → Prompt Design → LLM Processing → Structured Output
     ↓              ↓              ↓              ↓
  Natural      System Prompt   Token Generation  Formatted
  Language   + User Message   + Context Window    Response
```

## 📋 Types of Prompting Techniques

| Technique | File | Complexity | Use Case | Example Scenario |
|-----------|------|------------|----------|------------------|
| **Zero Shot** | `01_chapter.py` | ⭐ | Direct instructions | "Translate this text to French" |
| **Few Shot** | `02_chapter.py` | ⭐⭐ | Learning from examples | "Here are 3 examples of good emails..." |
| **Structured Output** | `03_chapter.py` | ⭐⭐⭐ | Formatted responses | JSON, XML, CSV output |
| **Chain of Thought** | `04_chapter.py` | ⭐⭐⭐⭐ | Complex reasoning | Multi-step problem solving |

## 🎯 1. Zero Shot Prompting

**Definition**: Directly providing instructions to the LLM without examples.

**Characteristics**:
- Single, clear instruction
- No prior examples
- Relies on model's pre-training
- Simplest form of prompting

**Flow Diagram**:
```
User Query → System Prompt → LLM → Direct Response
    ↓              ↓           ↓         ↓
"Summarize"   "You are a    GPT-4   "Here's the
this text"    helpful AI"           summary..."
```

**When to Use**:
- ✅ Simple, well-defined tasks
- ✅ Common operations (translation, summarization)
- ✅ When model has sufficient training data
- ❌ Complex or domain-specific tasks

## 🎯 2. Few Shot Prompting

**Definition**: Providing examples along with instructions to guide the model's behavior.

**Structure**:
```
System Prompt
+ Example 1: Input → Expected Output
+ Example 2: Input → Expected Output
+ Example 3: Input → Expected Output
+ Current Task: Input → ?
```

**Benefits**:
- 📈 Better accuracy on specific tasks
- 🎯 Consistent output format
- 🧠 Model learns patterns from examples
- 🔄 Adaptable to various domains

**Example Pattern**:
```
Examples:
Input: "The weather is nice" → Sentiment: Positive
Input: "I hate this product" → Sentiment: Negative
Input: "It's okay, I guess" → Sentiment: Neutral

Your turn:
Input: "This movie was amazing!" → Sentiment: ?
```

## 🎯 3. Structured Output Prompting

**Definition**: Combining few-shot learning with specific output formatting requirements.

**Common Output Formats**:

| Format | Use Case | Example Structure |
|--------|----------|-------------------|
| **JSON** | APIs, Data Processing | `{"name": "value", "score": 85}` |
| **CSV** | Data Export | `name,age,city\nJohn,25,NYC` |
| **XML** | Document Processing | `<person><name>John</name></person>` |
| **Markdown** | Documentation | `## Header\n- List item` |

**Template Structure**:
```
SYSTEM: You are an expert data formatter.

EXAMPLES:
Input: "John is 25 and lives in NYC"
Output: {"name": "John", "age": 25, "city": "NYC"}

Input: "Sarah, age 30, from London"
Output: {"name": "Sarah", "age": 30, "city": "London"}

INSTRUCTIONS:
- Always return valid JSON
- Include all available information
- Use null for missing data

YOUR TASK:
Input: [user_input]
Output:
```

## 🎯 4. Chain of Thought (CoT) Prompting

**Definition**: Breaking complex problems into step-by-step reasoning processes.

**CoT Process Flow**:
```
Complex Problem
       ↓
   Step 1: Identify key components
       ↓
   Step 2: Analyze relationships
       ↓
   Step 3: Apply logical reasoning
       ↓
   Step 4: Synthesize conclusion
       ↓
   Final Answer
```

**Types of CoT**:

### Manual CoT
- Explicitly request step-by-step thinking
- Example: "Let's think step by step..."

### Auto CoT
- Multiple LLM calls with intermediate reasoning
- Each step builds on the previous

### Tree of Thoughts
- Multiple reasoning paths
- Best path selection

**Implementation Pattern**:
```python
# Step 1: Problem Analysis
analysis_prompt = "Analyze this problem and identify key components..."

# Step 2: Reasoning
reasoning_prompt = "Based on the analysis, what logical steps should we follow..."

# Step 3: Solution
solution_prompt = "Using the reasoning above, provide the final answer..."
```

## 🔄 Prompting Best Practices

### ✅ Do's
- **Be Specific**: Clear, unambiguous instructions
- **Provide Context**: Relevant background information
- **Use Examples**: Show desired input/output patterns
- **Set Constraints**: Define boundaries and limitations
- **Iterate**: Refine prompts based on results

### ❌ Don'ts
- **Avoid Ambiguity**: Unclear or conflicting instructions
- **Don't Overwhelm**: Too many examples or complex instructions
- **Skip Validation**: Not testing prompt effectiveness
- **Ignore Context**: Missing important background information

## 📊 Effectiveness Comparison

| Metric | Zero Shot | Few Shot | Structured | Chain of Thought |
|--------|-----------|----------|------------|------------------|
| **Setup Time** | 🟢 Fast | 🟡 Medium | 🟡 Medium | 🔴 Slow |
| **Accuracy** | 🟡 Variable | 🟢 Good | 🟢 Good | 🟢 Excellent |
| **Consistency** | 🟡 Variable | 🟢 High | 🟢 Very High | 🟢 High |
| **Token Usage** | 🟢 Low | 🟡 Medium | 🟡 Medium | 🔴 High |
| **Complex Tasks** | 🔴 Poor | 🟡 Fair | 🟡 Fair | 🟢 Excellent |

## 🛠️ Implementation Files

### `01_chapter.py` - Zero Shot Implementation
- Basic prompt structure
- System message setup
- Direct instruction examples
- Error handling patterns

### `02_chapter.py` - Few Shot Implementation
- Example formatting
- Pattern recognition
- Context building
- Consistent output generation

### `03_chapter.py` - Structured Output Implementation
- JSON schema validation
- Output format enforcement
- Data type consistency
- Error recovery mechanisms

### `04_chapter.py` - Chain of Thought Implementation
- Multi-step reasoning
- Intermediate result handling
- Complex problem decomposition
- Reasoning chain validation

## 🚀 Getting Started

1. **Install Dependencies**:
   ```bash
   pip install openai python-dotenv
   ```

2. **Set Environment Variables**:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

3. **Run Examples**:
   ```bash
   python 01_chapter.py  # Zero Shot
   python 02_chapter.py  # Few Shot
   python 03_chapter.py  # Structured
   python 04_chapter.py  # Chain of Thought
   ```

## 📈 Advanced Considerations

### Prompt Engineering Strategies
- **Progressive Prompting**: Start simple, add complexity
- **Negative Prompting**: Specify what NOT to do
- **Role-based Prompting**: Assign specific personas
- **Temperature Control**: Adjust creativity vs. consistency

### Performance Optimization
- **Token Efficiency**: Minimize unnecessary tokens
- **Caching**: Reuse successful prompt patterns
- **Batch Processing**: Handle multiple requests efficiently
- **Fallback Strategies**: Handle edge cases gracefully

## 🔗 Related Concepts
- **RAG (Retrieval Augmented Generation)**: Enhancing prompts with external knowledge
- **Agent Frameworks**: Using prompts to control AI behavior
- **Fine-tuning**: When prompting isn't sufficient
- **Evaluation Metrics**: Measuring prompt effectiveness

---

*This directory serves as a practical introduction to prompt engineering techniques that form the foundation of modern AI applications.*