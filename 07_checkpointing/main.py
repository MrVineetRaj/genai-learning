from dotenv import load_dotenv

load_dotenv()
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.mongodb import MongoDBSaver


llm = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai"
)

class State(TypedDict):
    message: Annotated[list, add_messages]

def chatbot(state:State):
    res = llm.invoke(state.get("message"))
    print("\n\nInside chatbot node", state)
    return {"message" : [res]}


graph_builder = StateGraph(State)
graph_builder.add_node("chatbot",chatbot)


graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot",END)


def compile_graph_with_checkpointer(checkpointer):
    graph = graph_builder.compile(checkpointer=checkpointer)
    return graph

DB_URI = "mongodb://localhost:27017/lg"

with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:

    graph_with_checkpointer = compile_graph_with_checkpointer(checkpointer)

    config = {
        "configurable":{
            "thread_id":"vineet"
        }
    }


    updated_state = graph_with_checkpointer.invoke(State({"message":["Hi my name is vineet raj"]}),config=config)
    print("\n\nupdated_state",updated_state)



#  State = { messages: ["Hey there"]}