# LangGraph - Advanced AI Workflow Orchestration

LangGraph is a sophisticated framework for building stateful, multi-actor applications with Large Language Models (LLMs). It extends LangChain's capabilities by providing graph-based workflow orchestration, enabling complex AI agents that can plan, execute, and iterate through multi-step processes with conditional logic and state management.

## 📚 Overview

LangGraph is revolutionary because:
- 🔄 **Stateful Workflows**: Maintain state across multiple steps and interactions
- 🌐 **Graph-based Logic**: Define complex workflows as directed graphs
- 🤖 **Multi-Agent Systems**: Coordinate multiple AI agents working together
- 🔀 **Conditional Routing**: Dynamic decision-making based on intermediate results
- 📊 **Visual Workflows**: Visualize and debug complex AI processes
- 🧠 **Memory Management**: Persistent state and conversation history

## 🏗️ LangGraph Architecture

```
Input → Graph Definition → Node Execution → State Updates → Conditional Routes → Output
  ↓           ↓                ↓               ↓               ↓              ↓
User      Workflow         Agent/Tool      State Store    Decision Logic   Result
Query     + Nodes          Processing      + Memory       + Routing        + History
```

## 📋 LangGraph Core Components

| Component | Purpose | Implementation | Example Use Case |
|-----------|---------|----------------|------------------|
| **StateGraph** | Graph workflow definition | Graph structure with nodes | Multi-step reasoning |
| **Nodes** | Individual processing units | Functions or agents | Research, analysis, writing |
| **Edges** | Connections between nodes | Conditional/unconditional | Route based on results |
| **State** | Shared data across nodes | TypedDict/Pydantic models | Conversation context |
| **Checkpoints** | State persistence | Memory backends | Resume workflows |

## 🎯 1. Graph Definition and State Management

### **Definition**: Create stateful workflows with shared context across multiple processing nodes.

### **Graph Architecture Flow**:
```
State Definition → Node Registration → Edge Configuration → Graph Compilation → Execution
       ↓                 ↓                 ↓                   ↓              ↓
  TypedDict         Function Nodes    Conditional Logic    Executable     Stateful
  + Schema          + Agent Nodes     + Routing Rules      Graph          Processing
```

### **Key Components**:

#### **State Schema Definition**:
```python
from typing import TypedDict, List, Optional, Annotated
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """State schema for the workflow"""
    
    # Core workflow data
    messages: Annotated[List, add_messages]  # Conversation history
    current_step: str                        # Current processing step
    iteration_count: int                     # Number of iterations
    
    # Task-specific data
    research_results: Optional[List[dict]]   # Research findings
    analysis_complete: bool                  # Analysis status flag
    final_output: Optional[str]              # Final result
    
    # Metadata
    user_input: str                         # Original user query
    workflow_type: str                      # Type of workflow
    error_messages: List[str]               # Error tracking
    
    # Agent coordination
    next_agent: Optional[str]               # Which agent to run next
    agent_outputs: dict                     # Outputs from each agent

def create_initial_state(user_input: str, workflow_type: str = "default") -> AgentState:
    """Create initial state for workflow"""
    
    return AgentState(
        messages=[],
        current_step="start",
        iteration_count=0,
        research_results=None,
        analysis_complete=False,
        final_output=None,
        user_input=user_input,
        workflow_type=workflow_type,
        error_messages=[],
        next_agent=None,
        agent_outputs={}
    )
```

#### **Graph Construction**:
```python
from langgraph.graph import StateGraph

def create_research_workflow() -> StateGraph:
    """Create a multi-step research and analysis workflow"""
    
    # Initialize graph with state schema
    workflow = StateGraph(AgentState)
    
    # Add processing nodes
    workflow.add_node("researcher", research_agent_node)
    workflow.add_node("analyzer", analysis_agent_node)
    workflow.add_node("writer", writing_agent_node)
    workflow.add_node("reviewer", review_agent_node)
    workflow.add_node("finalizer", finalize_output_node)
    
    # Define workflow edges
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "analyzer")
    workflow.add_conditional_edges(
        "analyzer",
        should_continue_analysis,  # Decision function
        {
            "continue": "researcher",  # More research needed
            "proceed": "writer"        # Ready for writing
        }
    )
    workflow.add_edge("writer", "reviewer")
    workflow.add_conditional_edges(
        "reviewer",
        review_decision,
        {
            "revise": "writer",        # Needs revision
            "approve": "finalizer"     # Ready to finalize
        }
    )
    workflow.add_edge("finalizer", END)
    
    # Compile the graph
    return workflow.compile()

def should_continue_analysis(state: AgentState) -> str:
    """Conditional logic for continuing analysis"""
    
    # Check if we have enough research data
    if not state.get("research_results"):
        return "continue"
    
    # Check research quality
    results = state["research_results"]
    if len(results) < 3:
        return "continue"
    
    # Check iteration limit
    if state.get("iteration_count", 0) >= 5:
        return "proceed"
    
    return "proceed"
```

## 🎯 2. Agent Nodes and Processing

### **Definition**: Implement individual processing nodes that perform specific tasks within the workflow.

### **Node Processing Flow**:
```
State Input → Node Logic → Agent/Tool Execution → State Updates → Next Node
     ↓            ↓              ↓                   ↓             ↓
Previous      Business       LLM/API Calls      Modify State  Routing
Results       Logic          + External Tools    + Results     Decision
```

### **Agent Node Implementations**:

#### **Research Agent Node**:
```python
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun

async def research_agent_node(state: AgentState) -> AgentState:
    """Research agent that gathers information"""
    
    llm = ChatOpenAI(model="gpt-4", temperature=0.1)
    search_tool = DuckDuckGoSearchRun()
    
    try:
        # Get research query from user input
        user_query = state["user_input"]
        
        # Generate research queries
        research_prompt = f"""
        Based on this user query: "{user_query}"
        
        Generate 3 specific search queries to gather comprehensive information.
        Focus on different aspects: facts, recent developments, expert opinions.
        
        Return only the search queries, one per line.
        """
        
        response = await llm.ainvoke(research_prompt)
        search_queries = response.content.strip().split('\n')
        
        # Perform searches
        research_results = []
        for query in search_queries[:3]:  # Limit to 3 queries
            try:
                search_result = search_tool.run(query.strip())
                research_results.append({
                    "query": query.strip(),
                    "results": search_result[:500],  # Limit length
                    "timestamp": datetime.now().isoformat()
                })
            except Exception as e:
                research_results.append({
                    "query": query.strip(),
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
        
        # Update state
        new_state = state.copy()
        new_state["research_results"] = research_results
        new_state["current_step"] = "research_complete"
        new_state["iteration_count"] = state.get("iteration_count", 0) + 1
        new_state["messages"].append({
            "role": "assistant",
            "content": f"Research completed. Found information for {len(research_results)} queries."
        })
        
        return new_state
        
    except Exception as e:
        # Error handling
        error_state = state.copy()
        error_state["error_messages"].append(f"Research agent error: {str(e)}")
        error_state["current_step"] = "research_error"
        return error_state
```

#### **Analysis Agent Node**:
```python
async def analysis_agent_node(state: AgentState) -> AgentState:
    """Analysis agent that processes research results"""
    
    llm = ChatOpenAI(model="gpt-4", temperature=0.2)
    
    try:
        research_data = state.get("research_results", [])
        user_query = state["user_input"]
        
        # Prepare analysis prompt
        research_summary = "\n\n".join([
            f"Query: {item['query']}\nResults: {item.get('results', 'No results')}"
            for item in research_data
        ])
        
        analysis_prompt = f"""
        Original User Query: {user_query}
        
        Research Data:
        {research_summary}
        
        Analyze this research data and provide:
        
        1. KEY FINDINGS:
           - Main insights from the research
           - Important facts and statistics
           - Recent developments
        
        2. PATTERNS & TRENDS:
           - Common themes across sources
           - Emerging trends
           - Conflicting information (if any)
        
        3. QUALITY ASSESSMENT:
           - Reliability of sources
           - Completeness of information
           - Gaps that need more research
        
        4. SYNTHESIS:
           - How the findings relate to the original query
           - Preliminary conclusions
           - Areas needing deeper investigation
        
        Be thorough but concise. Focus on actionable insights.
        """
        
        response = await llm.ainvoke(analysis_prompt)
        analysis_result = response.content
        
        # Determine if analysis is complete
        completeness_prompt = f"""
        Based on this analysis: {analysis_result[:1000]}...
        
        For the original query: "{user_query}"
        
        Is this analysis sufficient to provide a comprehensive answer?
        Consider:
        - Coverage of key aspects
        - Depth of information
        - Quality of sources
        
        Respond with only: COMPLETE or INSUFFICIENT
        If INSUFFICIENT, briefly explain what's missing.
        """
        
        completeness_response = await llm.ainvoke(completeness_prompt)
        is_complete = "COMPLETE" in completeness_response.content.upper()
        
        # Update state
        new_state = state.copy()
        new_state["agent_outputs"]["analysis"] = analysis_result
        new_state["analysis_complete"] = is_complete
        new_state["current_step"] = "analysis_complete" if is_complete else "analysis_insufficient"
        new_state["messages"].append({
            "role": "assistant", 
            "content": f"Analysis completed. Quality: {'High' if is_complete else 'Needs improvement'}"
        })
        
        return new_state
        
    except Exception as e:
        error_state = state.copy()
        error_state["error_messages"].append(f"Analysis agent error: {str(e)}")
        error_state["current_step"] = "analysis_error"
        return error_state
```

#### **Writing Agent Node**:
```python
async def writing_agent_node(state: AgentState) -> AgentState:
    """Writing agent that creates comprehensive responses"""
    
    llm = ChatOpenAI(model="gpt-4", temperature=0.3)
    
    try:
        user_query = state["user_input"]
        analysis = state["agent_outputs"].get("analysis", "")
        research_results = state.get("research_results", [])
        
        # Prepare writing prompt
        writing_prompt = f"""
        User Query: {user_query}
        
        Analysis: {analysis}
        
        Create a comprehensive, well-structured response that:
        
        1. DIRECTLY addresses the user's query
        2. INCORPORATES key findings from the analysis
        3. PROVIDES specific examples and evidence
        4. MAINTAINS a clear, engaging writing style
        5. INCLUDES proper structure with headers/sections if needed
        6. CITES sources where appropriate
        
        Structure Guidelines:
        - Start with a clear answer to the main question
        - Support with detailed explanations
        - Include relevant examples or case studies
        - End with actionable insights or next steps
        
        Tone: Professional yet accessible
        Length: Comprehensive but focused (aim for 500-800 words)
        """
        
        response = await llm.ainvoke(writing_prompt)
        written_content = response.content
        
        # Update state
        new_state = state.copy()
        new_state["agent_outputs"]["written_response"] = written_content
        new_state["current_step"] = "writing_complete"
        new_state["messages"].append({
            "role": "assistant",
            "content": "Draft response has been written and is ready for review."
        })
        
        return new_state
        
    except Exception as e:
        error_state = state.copy()
        error_state["error_messages"].append(f"Writing agent error: {str(e)}")
        error_state["current_step"] = "writing_error"
        return error_state
```

## 🎯 3. Conditional Logic and Routing

### **Definition**: Implement intelligent decision-making logic to route workflow execution based on intermediate results.

### **Conditional Routing Flow**:
```
Node Output → Condition Evaluation → Route Decision → Next Node Selection → State Transition
     ↓               ↓                    ↓                ↓                  ↓
Agent Result   Business Logic      Branch Choice     Target Node        Updated State
+ Metadata     + Quality Checks    + Fallbacks       + Parameters       + Routing Info
```

### **Advanced Routing Functions**:

#### **Quality-Based Routing**:
```python
def review_decision(state: AgentState) -> str:
    """Advanced review logic for quality assessment"""
    
    written_content = state["agent_outputs"].get("written_response", "")
    user_query = state["user_input"]
    error_count = len(state.get("error_messages", []))
    iteration_count = state.get("iteration_count", 0)
    
    # Safety checks
    if error_count > 3:
        return "finalize"  # Too many errors, finalize with current state
    
    if iteration_count > 10:
        return "finalize"  # Prevent infinite loops
    
    if not written_content:
        return "revise"  # No content to review
    
    # Content quality checks
    quality_score = assess_content_quality(written_content, user_query)
    
    # Routing logic
    if quality_score >= 0.8:
        return "approve"
    elif quality_score >= 0.6:
        return "minor_revise"
    else:
        return "revise"

def assess_content_quality(content: str, query: str) -> float:
    """Assess content quality using multiple criteria"""
    
    score = 0.0
    
    # Length check (reasonable response length)
    if 200 <= len(content) <= 2000:
        score += 0.2
    
    # Query relevance check (simple keyword matching)
    query_keywords = set(query.lower().split())
    content_words = set(content.lower().split())
    relevance = len(query_keywords.intersection(content_words)) / len(query_keywords)
    score += relevance * 0.3
    
    # Structure check (headers, paragraphs)
    structure_score = 0
    if "\n\n" in content:  # Multiple paragraphs
        structure_score += 0.1
    if any(marker in content for marker in ["##", "**", "1.", "-"]):  # Formatting
        structure_score += 0.1
    score += structure_score
    
    # Completeness check (conclusion/summary)
    if any(word in content.lower() for word in ["conclusion", "summary", "in summary", "overall"]):
        score += 0.2
    
    return min(score, 1.0)  # Cap at 1.0

def dynamic_routing_with_llm(state: AgentState) -> str:
    """Use LLM for intelligent routing decisions"""
    
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    
    current_state_summary = f"""
    Current workflow state:
    - Step: {state.get('current_step', 'unknown')}
    - Iteration: {state.get('iteration_count', 0)}
    - Errors: {len(state.get('error_messages', []))}
    - Analysis complete: {state.get('analysis_complete', False)}
    - Written content available: {'written_response' in state.get('agent_outputs', {})}
    """
    
    routing_prompt = f"""
    {current_state_summary}
    
    Based on the current state, what should be the next action?
    
    Options:
    - continue: Continue current processing
    - revise: Revise current output
    - approve: Approve and move forward
    - finalize: Complete the workflow
    - retry: Retry current step
    
    Consider:
    - Quality of current outputs
    - Number of iterations (avoid infinite loops)
    - Error count (stop if too many errors)
    - Workflow progress
    
    Respond with only the option name.
    """
    
    try:
        response = llm.invoke(routing_prompt)
        decision = response.content.strip().lower()
        
        # Validate decision
        valid_options = ["continue", "revise", "approve", "finalize", "retry"]
        if decision in valid_options:
            return decision
        else:
            return "finalize"  # Default fallback
            
    except Exception:
        return "finalize"  # Error fallback
```

## 🎯 4. Multi-Agent Coordination

### **Definition**: Coordinate multiple specialized agents working together on complex tasks.

### **Multi-Agent Flow**:
```
Task Assignment → Agent Selection → Parallel Execution → Result Aggregation → Coordination
       ↓               ↓               ↓                    ↓                  ↓
  Specialized      Best Agent       Concurrent           Merge Results    Next Phase
  Sub-tasks        Selection        Processing           + Conflict        Planning
                                                        Resolution
```

### **Agent Coordination System**:

#### **Agent Registry and Selection**:
```python
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Callable

class AgentType(Enum):
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    WRITER = "writer"
    REVIEWER = "reviewer"
    SPECIALIST = "specialist"

@dataclass
class AgentCapability:
    """Define agent capabilities and specializations"""
    agent_type: AgentType
    specializations: List[str]
    max_concurrent: int
    processing_time_estimate: float
    quality_score: float

class MultiAgentCoordinator:
    """Coordinate multiple agents in a workflow"""
    
    def __init__(self):
        self.agents = self._initialize_agents()
        self.task_queue = []
        self.active_tasks = {}
    
    def _initialize_agents(self) -> Dict[str, AgentCapability]:
        """Initialize available agents"""
        
        return {
            "web_researcher": AgentCapability(
                AgentType.RESEARCHER,
                ["web_search", "fact_checking", "current_events"],
                max_concurrent=3,
                processing_time_estimate=30.0,
                quality_score=0.8
            ),
            "academic_researcher": AgentCapability(
                AgentType.RESEARCHER,
                ["academic_papers", "scholarly_research", "citations"],
                max_concurrent=2,
                processing_time_estimate=60.0,
                quality_score=0.9
            ),
            "data_analyst": AgentCapability(
                AgentType.ANALYST,
                ["statistics", "data_interpretation", "trends"],
                max_concurrent=2,
                processing_time_estimate=45.0,
                quality_score=0.85
            ),
            "content_writer": AgentCapability(
                AgentType.WRITER,
                ["technical_writing", "explanatory_content", "summaries"],
                max_concurrent=1,
                processing_time_estimate=40.0,
                quality_score=0.9
            ),
            "quality_reviewer": AgentCapability(
                AgentType.REVIEWER,
                ["fact_checking", "quality_assessment", "editing"],
                max_concurrent=2,
                processing_time_estimate=25.0,
                quality_score=0.95
            )
        }
    
    def select_best_agent(self, task_type: str, requirements: List[str]) -> str:
        """Select the best agent for a specific task"""
        
        best_agent = None
        best_score = 0
        
        for agent_id, capability in self.agents.items():
            # Calculate compatibility score
            specialization_match = len(
                set(capability.specializations).intersection(set(requirements))
            ) / len(requirements)
            
            # Consider quality and availability
            availability_score = 1.0  # Simplified - could check actual availability
            
            total_score = (
                specialization_match * 0.6 +
                capability.quality_score * 0.3 +
                availability_score * 0.1
            )
            
            if total_score > best_score:
                best_score = total_score
                best_agent = agent_id
        
        return best_agent

async def multi_agent_research_node(state: AgentState) -> AgentState:
    """Coordinate multiple agents for comprehensive research"""
    
    coordinator = MultiAgentCoordinator()
    user_query = state["user_input"]
    
    # Define research tasks
    research_tasks = [
        {
            "type": "web_research",
            "requirements": ["web_search", "current_events"],
            "query": f"Recent developments: {user_query}"
        },
        {
            "type": "academic_research", 
            "requirements": ["academic_papers", "scholarly_research"],
            "query": f"Academic perspective: {user_query}"
        },
        {
            "type": "data_analysis",
            "requirements": ["statistics", "trends"],
            "query": f"Statistical analysis: {user_query}"
        }
    ]
    
    # Execute tasks concurrently
    results = {}
    tasks = []
    
    for task in research_tasks:
        # Select best agent
        agent_id = coordinator.select_best_agent(task["type"], task["requirements"])
        
        # Create async task
        task_coroutine = execute_agent_task(agent_id, task, state)
        tasks.append((task["type"], task_coroutine))
    
    # Wait for all tasks to complete
    for task_type, task_coroutine in tasks:
        try:
            result = await task_coroutine
            results[task_type] = result
        except Exception as e:
            results[task_type] = {"error": str(e)}
    
    # Aggregate results
    aggregated_results = aggregate_research_results(results, user_query)
    
    # Update state
    new_state = state.copy()
    new_state["research_results"] = aggregated_results
    new_state["agent_outputs"]["multi_agent_research"] = results
    new_state["current_step"] = "multi_agent_research_complete"
    
    return new_state

def aggregate_research_results(results: Dict, query: str) -> List[dict]:
    """Intelligently aggregate results from multiple agents"""
    
    aggregated = []
    
    for task_type, result in results.items():
        if "error" not in result:
            aggregated.append({
                "source_agent": task_type,
                "content": result.get("content", ""),
                "confidence": result.get("confidence", 0.7),
                "timestamp": datetime.now().isoformat(),
                "relevance_score": calculate_relevance(result.get("content", ""), query)
            })
    
    # Sort by relevance and confidence
    aggregated.sort(key=lambda x: x["relevance_score"] * x["confidence"], reverse=True)
    
    return aggregated

def calculate_relevance(content: str, query: str) -> float:
    """Calculate relevance score between content and query"""
    
    # Simplified relevance calculation
    query_words = set(query.lower().split())
    content_words = set(content.lower().split())
    
    if not query_words:
        return 0.0
    
    intersection = query_words.intersection(content_words)
    return len(intersection) / len(query_words)
```

## 🎯 5. Workflow Execution and Monitoring

### **Definition**: Execute complex workflows with real-time monitoring and error handling.

### **Execution Monitoring Flow**:
```
Workflow Start → Step Execution → Progress Tracking → Error Handling → Result Collection
       ↓              ↓               ↓                ↓                ↓
   Initial State   Node Processing   Status Updates   Error Recovery   Final Output
   + Config        + Timeouts        + Metrics        + Fallbacks      + Metadata
```

### **Execution Engine**:

#### **Workflow Executor**:
```python
import asyncio
from typing import AsyncGenerator
import time

class WorkflowExecutor:
    """Execute and monitor LangGraph workflows"""
    
    def __init__(self, graph):
        self.graph = graph
        self.execution_history = []
        self.performance_metrics = {}
    
    async def execute_with_monitoring(
        self, 
        initial_state: AgentState,
        stream_updates: bool = True
    ) -> AsyncGenerator[dict, None]:
        """Execute workflow with real-time monitoring"""
        
        start_time = time.time()
        step_count = 0
        
        try:
            # Stream execution steps
            async for update in self.graph.astream(initial_state):
                step_count += 1
                step_time = time.time()
                
                # Process update
                node_name = list(update.keys())[0] if update else "unknown"
                node_output = list(update.values())[0] if update else {}
                
                # Create monitoring update
                monitoring_update = {
                    "step": step_count,
                    "node": node_name,
                    "timestamp": datetime.now().isoformat(),
                    "execution_time": step_time - start_time,
                    "state_size": len(str(node_output)),
                    "current_step": node_output.get("current_step", "unknown"),
                    "error_count": len(node_output.get("error_messages", [])),
                    "status": "processing"
                }
                
                # Store execution history
                self.execution_history.append(monitoring_update)
                
                if stream_updates:
                    yield monitoring_update
                
                # Check for completion
                if node_name == "__end__":
                    final_update = {
                        "status": "completed",
                        "total_steps": step_count,
                        "total_time": time.time() - start_time,
                        "final_state": node_output
                    }
                    
                    if stream_updates:
                        yield final_update
                    
                    break
                    
        except Exception as e:
            error_update = {
                "status": "error",
                "error": str(e),
                "step": step_count,
                "timestamp": datetime.now().isoformat()
            }
            
            if stream_updates:
                yield error_update
    
    async def execute_with_timeout(
        self, 
        initial_state: AgentState, 
        timeout_seconds: int = 300
    ) -> AgentState:
        """Execute workflow with timeout protection"""
        
        try:
            # Execute with timeout
            final_state = await asyncio.wait_for(
                self.graph.ainvoke(initial_state),
                timeout=timeout_seconds
            )
            
            return final_state
            
        except asyncio.TimeoutError:
            # Handle timeout
            timeout_state = initial_state.copy()
            timeout_state["error_messages"].append(
                f"Workflow timed out after {timeout_seconds} seconds"
            )
            timeout_state["current_step"] = "timeout_error"
            
            return timeout_state
    
    def get_performance_summary(self) -> dict:
        """Get workflow performance analytics"""
        
        if not self.execution_history:
            return {"error": "No execution history available"}
        
        # Calculate metrics
        total_steps = len(self.execution_history)
        total_time = self.execution_history[-1]["execution_time"]
        avg_step_time = total_time / total_steps if total_steps > 0 else 0
        
        # Node performance
        node_counts = {}
        node_times = {}
        
        for step in self.execution_history:
            node = step["node"]
            node_counts[node] = node_counts.get(node, 0) + 1
            
            if node not in node_times:
                node_times[node] = []
            node_times[node].append(step["execution_time"])
        
        return {
            "summary": {
                "total_steps": total_steps,
                "total_execution_time": total_time,
                "average_step_time": avg_step_time,
                "unique_nodes": len(node_counts)
            },
            "node_performance": {
                node: {
                    "executions": count,
                    "avg_time": sum(node_times[node]) / len(node_times[node]),
                    "total_time": sum(node_times[node])
                }
                for node, count in node_counts.items()
            },
            "timeline": self.execution_history
        }
```

## 🔄 Complete LangGraph Implementation

### **End-to-End Workflow Example**:

```python
from langgraph.graph import StateGraph, END, START

async def create_complete_research_assistant():
    """Create a comprehensive research assistant workflow"""
    
    # Create the workflow graph
    workflow = StateGraph(AgentState)
    
    # Add all nodes
    workflow.add_node("input_processor", process_user_input)
    workflow.add_node("task_planner", plan_research_tasks) 
    workflow.add_node("multi_researcher", multi_agent_research_node)
    workflow.add_node("analyzer", analysis_agent_node)
    workflow.add_node("writer", writing_agent_node)
    workflow.add_node("reviewer", review_agent_node)
    workflow.add_node("output_formatter", format_final_output)
    
    # Define the workflow
    workflow.add_edge(START, "input_processor")
    workflow.add_edge("input_processor", "task_planner")
    workflow.add_edge("task_planner", "multi_researcher")
    workflow.add_edge("multi_researcher", "analyzer")
    
    # Conditional analysis loop
    workflow.add_conditional_edges(
        "analyzer",
        should_continue_analysis,
        {
            "continue": "multi_researcher",  # More research needed
            "proceed": "writer"             # Ready for writing
        }
    )
    
    # Writing and review loop
    workflow.add_edge("writer", "reviewer")
    workflow.add_conditional_edges(
        "reviewer", 
        review_decision,
        {
            "revise": "writer",            # Needs revision
            "approve": "output_formatter"  # Ready to finalize
        }
    )
    
    workflow.add_edge("output_formatter", END)
    
    # Compile and return
    return workflow.compile()

async def run_research_assistant(user_query: str):
    """Run the complete research assistant workflow"""
    
    # Create workflow
    workflow = await create_complete_research_assistant()
    executor = WorkflowExecutor(workflow)
    
    # Create initial state
    initial_state = create_initial_state(user_query, "research_assistant")
    
    print(f"🚀 Starting research assistant for: {user_query}")
    
    # Execute with monitoring
    async for update in executor.execute_with_monitoring(initial_state):
        if update["status"] == "processing":
            print(f"⏳ Step {update['step']}: {update['node']} - {update['current_step']}")
        elif update["status"] == "completed":
            print(f"✅ Workflow completed in {update['total_time']:.2f} seconds")
            print(f"📊 Total steps: {update['total_steps']}")
            
            # Get final result
            final_state = update["final_state"]
            final_output = final_state.get("final_output", "No output generated")
            
            print(f"\n📝 Final Result:\n{final_output}")
            
            # Get performance summary
            performance = executor.get_performance_summary()
            print(f"\n📈 Performance Summary:")
            print(f"Average step time: {performance['summary']['average_step_time']:.2f}s")
            
            return final_state
        elif update["status"] == "error":
            print(f"❌ Error: {update['error']}")
            return None

# Example usage
if __name__ == "__main__":
    import asyncio
    
    user_question = "What are the latest developments in quantum computing and their potential impact on cybersecurity?"
    
    result = asyncio.run(run_research_assistant(user_question))
```

## 📊 Advanced Features

### **Workflow Visualization**:
```python
def visualize_workflow(graph):
    """Create visual representation of workflow"""
    
    try:
        from IPython.display import Image, display
        
        # Generate graph visualization
        graph_image = graph.get_graph().draw_mermaid_png()
        
        # Save and display
        with open("workflow_diagram.png", "wb") as f:
            f.write(graph_image)
        
        display(Image("workflow_diagram.png"))
        
    except ImportError:
        print("Install graphviz and IPython for visualization")
```

### **Workflow Analytics**:
```python
def analyze_workflow_efficiency(execution_history: List[dict]) -> dict:
    """Analyze workflow for optimization opportunities"""
    
    # Bottleneck analysis
    step_times = [step["execution_time"] for step in execution_history]
    bottlenecks = []
    
    for i, step in enumerate(execution_history):
        if i > 0:
            step_duration = step_times[i] - step_times[i-1]
            if step_duration > np.mean(step_times) * 2:  # Significantly slower
                bottlenecks.append({
                    "step": step["step"],
                    "node": step["node"],
                    "duration": step_duration,
                    "severity": "high" if step_duration > np.mean(step_times) * 3 else "medium"
                })
    
    return {
        "bottlenecks": bottlenecks,
        "optimization_suggestions": generate_optimization_suggestions(bottlenecks),
        "efficiency_score": calculate_efficiency_score(execution_history)
    }
```

## 🚀 Getting Started

### **Prerequisites**:
```bash
pip install langgraph langchain-openai langchain-community python-dotenv
```

### **Basic Workflow Setup**:
```python
# main.py
import asyncio
from langgraph_workflow import create_complete_research_assistant, run_research_assistant

async def main():
    # Simple usage
    result = await run_research_assistant(
        "Explain the impact of artificial intelligence on healthcare"
    )
    
    if result:
        print("✅ Workflow completed successfully!")
    else:
        print("❌ Workflow failed")

if __name__ == "__main__":
    asyncio.run(main())
```

## 🔗 Related Technologies

- **LangChain**: Foundation framework for LLM applications
- **StateGraph**: Core graph execution engine
- **AsyncIO**: Asynchronous processing support
- **Pydantic**: Data validation and serialization
- **NetworkX**: Graph analysis and visualization
- **Redis**: State persistence and caching

---

*This directory demonstrates advanced AI workflow orchestration using LangGraph, enabling complex multi-agent systems with stateful processing and intelligent routing.*