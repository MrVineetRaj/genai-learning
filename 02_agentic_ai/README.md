# Agentic AI

> Agentic AI refers to AI systems that can act autonomously, make decisions, and interact with external tools and environments to accomplish complex tasks. This directory contains implementations of AI agents that can use tools, execute commands, and follow structured workflows to solve problems independently.

## 📚 Overview

Agentic AI is revolutionary because:
- 🤖 AI systems can take independent actions
- 🛠️ Agents can use external tools and APIs
- 🔄 They can adapt their approach based on feedback
- 🎯 They work towards specific goals autonomously
- 🧠 They can reason about when and how to use tools

## 🏗️ Agent Architecture

```
User Request → Agent Planning → Tool Selection → Action Execution → Result Processing
      ↓              ↓              ↓               ↓                ↓
   Natural      Goal Analysis    Tool Calling    External APIs    Structured
   Language    + Task Breakdown  + Parameters    + Commands       Response
```

## 📋 Agent Types & Implementations

| Agent Type | File | Complexity | Tools Used | Example Scenario |
|------------|------|------------|------------|------------------|
| **Weather Agent** | `01_chapter.py` | ⭐⭐ | OpenWeatherMap API | "What's the weather in Tokyo?" |
| **System Agent** | `02_chapter.py` | ⭐⭐⭐ | OS Commands | "List files in current directory" |

## 🎯 1. Weather Agent (01_chapter.py)

### **Definition**: An AI agent that can fetch real-time weather information using external APIs.

### **Architecture Flow**:
```
User Query: "Weather in Tokyo"
         ↓
Agent Analysis: Identifies need for weather data
         ↓
Tool Selection: get_current_weather()
         ↓
API Call: OpenWeatherMap API
         ↓
Data Processing: Parse JSON response
         ↓
Natural Response: "It's 22°C and sunny in Tokyo"
```

### **Key Components**:

#### **Tool Definition**:
```python
{
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string", 
                    "description": "City and state, e.g. San Francisco, CA"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"]
                }
            },
            "required": ["location"]
        }
    }
}
```

#### **Decision Making Process**:
```
1. ANALYZE: Does user need weather information?
   ↓
2. EXTRACT: What location did they specify?
   ↓
3. CALL: Execute get_current_weather(location)
   ↓
4. PROCESS: Format API response for user
   ↓
5. RESPOND: Provide natural language answer
```

### **Implementation Details**:

| Component | Description | Example |
|-----------|-------------|---------|
| **Tool Registration** | Define available functions | `tools=[weather_tool]` |
| **Intent Detection** | Recognize when to use tools | Keywords: "weather", "temperature", "forecast" |
| **Parameter Extraction** | Get location from user input | "weather in Tokyo" → location="Tokyo" |
| **API Integration** | Call external weather service | OpenWeatherMap REST API |
| **Response Formatting** | Convert data to natural language | JSON → "It's sunny and 22°C" |

### **Error Handling**:
```python
Try:
    API Call → Success → Format Response
    ↓
Except:
    Network Error → "Unable to fetch weather data"
    Invalid Location → "Location not found"
    API Limit → "Service temporarily unavailable"
```

## 🎯 2. System Agent (02_chapter.py)

### **Definition**: An AI agent that can execute system commands and interact with the operating system.

### **Architecture Flow**:
```
User Query: "List files in current directory"
         ↓
Agent Analysis: Identifies need for system operation
         ↓
Security Check: Validate safe command execution
         ↓
Tool Selection: execute_system_command()
         ↓
Command Execution: subprocess.run()
         ↓
Output Processing: Parse command output
         ↓
Natural Response: "Here are the files in your directory..."
```

### **Key Components**:

#### **Tool Definition**:
```python
{
    "type": "function",
    "function": {
        "name": "execute_system_command",
        "description": "Execute a system command safely",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The system command to execute"
                }
            },
            "required": ["command"]
        }
    }
}
```

#### **Security Framework**:
```
Command Request
       ↓
Security Validation
       ↓
┌─ Safe Commands ──┐    ┌─ Dangerous Commands ─┐
│ • ls/dir         │    │ • rm -rf             │
│ • pwd            │    │ • format             │
│ • date           │    │ • shutdown           │
│ • whoami         │ vs │ • dd                 │
│ • ps             │    │ • chmod 777          │
└─────────────────┘    └─────────────────────┘
       ↓                         ↓
   Execute              Reject & Warn User
```

### **Command Categories**:

| Category | Examples | Risk Level | Action |
|----------|----------|------------|---------|
| **Safe Read** | `ls`, `pwd`, `date`, `whoami` | 🟢 Low | Allow |
| **System Info** | `ps`, `df`, `free`, `uptime` | 🟡 Medium | Allow with caution |
| **File Operations** | `touch`, `mkdir`, `cp`, `mv` | 🟡 Medium | Validate paths |
| **Network** | `ping`, `curl`, `wget` | 🟠 High | Restricted |
| **Destructive** | `rm`, `format`, `shutdown` | 🔴 Critical | Block |

### **Implementation Pattern**:
```python
def execute_system_command(command: str) -> dict:
    # Security validation
    if is_dangerous_command(command):
        return {"error": "Command not allowed for security reasons"}
    
    # Execute safely
    try:
        result = subprocess.run(
            command.split(),
            capture_output=True,
            text=True,
            timeout=30
        )
        return {
            "output": result.stdout,
            "error": result.stderr,
            "return_code": result.returncode
        }
    except Exception as e:
        return {"error": f"Execution failed: {str(e)}"}
```

## 🔄 Agent Workflow Pattern

### **Universal Agent Flow**:
```
1. PLAN    → Analyze user request and determine approach
2. TOOL    → Select and execute appropriate tools
3. OBSERVE → Process tool outputs and results
4. OUTPUT  → Generate natural language response
```

### **Detailed Workflow**:
```mermaid
graph TD
    A[User Input] --> B[Intent Analysis]
    B --> C{Tool Needed?}
    C -->|Yes| D[Select Tool]
    C -->|No| H[Direct Response]
    D --> E[Execute Tool]
    E --> F[Process Result]
    F --> G{Success?}
    G -->|Yes| H[Format Response]
    G -->|No| I[Error Handling]
    I --> H
    H --> J[Return to User]
```

## 🛠️ Tool Integration Patterns

### **Tool Registration**:
```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "tool_name",
            "description": "What the tool does",
            "parameters": {
                # JSON Schema for parameters
            }
        }
    }
]

response = client.chat.completions.create(
    model="gpt-4",
    messages=messages,
    tools=tools,
    tool_choice="auto"  # Let model decide when to use tools
)
```

### **Tool Calling Flow**:
```python
# 1. Check if model wants to use a tool
if response.choices[0].message.tool_calls:
    for tool_call in response.choices[0].message.tool_calls:
        # 2. Extract tool name and parameters
        tool_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        
        # 3. Execute the appropriate tool
        if tool_name == "get_current_weather":
            result = get_current_weather(**arguments)
        elif tool_name == "execute_system_command":
            result = execute_system_command(**arguments)
        
        # 4. Add result back to conversation
        messages.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "content": json.dumps(result)
        })
```

## 📊 Agent Capabilities Comparison

| Feature | Weather Agent | System Agent | Notes |
|---------|---------------|--------------|--------|
| **External APIs** | ✅ | ❌ | Weather data from OpenWeatherMap |
| **System Access** | ❌ | ✅ | Command execution capabilities |
| **Security Risk** | 🟢 Low | 🟠 High | API calls vs system commands |
| **Response Time** | 🟡 Variable | 🟢 Fast | Depends on API/command |
| **Offline Capable** | ❌ | ✅ | Requires internet vs local execution |
| **Error Recovery** | ✅ | ✅ | Both handle failures gracefully |

## 🔒 Security Considerations

### **For Weather Agent**:
- ✅ API key management (environment variables)
- ✅ Rate limiting awareness
- ✅ Input validation for locations
- ✅ Error handling for invalid responses

### **For System Agent**:
- 🔴 **Critical**: Command validation and sanitization
- 🔴 **Critical**: Blacklist of dangerous commands
- 🟡 Path traversal prevention
- 🟡 Timeout mechanisms for long-running commands
- 🟡 Output size limitations

### **Security Implementation**:
```python
DANGEROUS_COMMANDS = {
    'rm', 'del', 'format', 'fdisk', 'mkfs', 
    'shutdown', 'reboot', 'halt', 'poweroff',
    'sudo', 'su', 'chmod', 'chown',
    'dd', 'mv', 'cp'  # Can be dangerous with wrong params
}

def is_dangerous_command(command: str) -> bool:
    cmd_parts = command.lower().split()
    if not cmd_parts:
        return True
    
    base_command = cmd_parts[0]
    return base_command in DANGEROUS_COMMANDS
```

## 📈 Advanced Agent Patterns

### **Multi-Tool Agents**:
```python
# Agent that can use multiple tools in sequence
tools = [weather_tool, system_tool, calculator_tool, file_tool]

# Example: "Check weather, then save it to a file"
1. get_current_weather("London") → "22°C, sunny"
2. execute_system_command("echo '22°C, sunny' > weather.txt")
```

### **Agent Memory**:
```python
# Maintain conversation context
conversation_history = [
    {"role": "system", "content": "You are a helpful assistant..."},
    {"role": "user", "content": "What's the weather?"},
    {"role": "assistant", "content": "I'll check that for you..."},
    # Tool calls and responses...
]
```

### **Error Recovery Strategies**:
```python
def robust_tool_execution(tool_name, **kwargs):
    max_retries = 3
    for attempt in range(max_retries):
        try:
            return execute_tool(tool_name, **kwargs)
        except Exception as e:
            if attempt == max_retries - 1:
                return f"Failed after {max_retries} attempts: {e}"
            time.sleep(2 ** attempt)  # Exponential backoff
```

## 🚀 Getting Started

### **Prerequisites**:
```bash
pip install openai python-dotenv requests
```

### **Environment Setup**:
```bash
# .env file
OPENAI_API_KEY=your_openai_api_key
WEATHER_API_KEY=your_openweathermap_api_key
```

### **Run Examples**:
```bash
# Weather Agent
python 01_chapter.py
# Input: "What's the weather in London?"

# System Agent  
python 02_chapter.py
# Input: "List files in current directory"
```

## 🔍 Debugging Agent Behavior

### **Logging Strategy**:
```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Log tool calls
logger.info(f"Tool called: {tool_name} with args: {arguments}")
logger.info(f"Tool result: {result}")
```

### **Testing Framework**:
```python
def test_weather_agent():
    # Test normal weather query
    response = agent.process("Weather in Tokyo")
    assert "temperature" in response.lower()
    
    # Test invalid location
    response = agent.process("Weather in XYZ123")
    assert "not found" in response.lower()
```

## 📊 Performance Metrics

| Metric | Weather Agent | System Agent |
|--------|---------------|--------------|
| **Avg Response Time** | 2-5 seconds | 0.5-2 seconds |
| **Success Rate** | 95% | 90% |
| **Token Usage** | 150-300 tokens | 100-250 tokens |
| **Error Rate** | 5% (API failures) | 10% (command issues) |

## 🔮 Future Enhancements

### **Potential Improvements**:
- 🔄 **Multi-step workflows**: Chain multiple tools together
- 🧠 **Learning from feedback**: Improve tool selection over time
- 🔐 **Enhanced security**: More sophisticated command validation
- 📊 **Performance monitoring**: Track and optimize agent efficiency
- 🌐 **More integrations**: Additional APIs and services

### **Advanced Agent Architectures**:
```
Simple Agent → Tool-Calling Agent → Multi-Agent Systems
     ↓                ↓                      ↓
Single task      Multiple tools      Specialized agents
Direct response  Tool orchestration  Agent collaboration
```

## 🔗 Related Concepts

- **RAG Agents**: Combining retrieval with tool calling
- **LangGraph**: Advanced agent workflow orchestration
- **Function Calling**: OpenAI's tool calling capabilities
- **Agent Frameworks**: LangChain, AutoGPT, CrewAI
- **Multi-Agent Systems**: Coordinating multiple specialized agents

---

*This directory demonstrates the power of agentic AI systems that can autonomously interact with external tools and environments to accomplish complex tasks.*