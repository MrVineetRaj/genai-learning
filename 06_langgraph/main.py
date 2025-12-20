from dotenv import load_dotenv

load_dotenv()
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from langchain.chat_models import init_chat_model


llm = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai"
)

class State(TypedDict):
    message: Annotated[list, add_messages]

def chatbot(state:State):
    res = llm.invoke(state.get("message"))
    print("Inside chatbot node", state,"\n\n\n\n")
    return {"message" : [res]}

def samplenode(state:State):
    print("Inside samplenode node", state,"\n\n\n\n\n")
    return { "message" : ["Sample message"]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot",chatbot)
graph_builder.add_node("samplenode",samplenode)

graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot","samplenode")
graph_builder.add_edge("samplenode",END)


graph = graph_builder.compile()


updated_state = graph.invoke(State({"message":["Hi my name is vineet raj"]}))
print("updated_state",updated_state)



#  State = { messages: ["Hey there"]}