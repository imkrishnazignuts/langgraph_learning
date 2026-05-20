from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,END
from langgraph.graph.message import add_messages
from typing import Annotated,TypedDict
from langchain.messages import AIMessage,HumanMessage
from dotenv import load_dotenv

load_dotenv()
class GraphState(TypedDict):
    messages :Annotated[list,add_messages]
    calculator:bool
    result:str

llm = ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0.1
)


def decision_node(state:GraphState):
    question = state["messages"][-1].content.lower()
    
    math_keywords = ["+", "-", "*", "/", "calculate", "what is"]

    is_calc = any(keyword in question for keyword in math_keywords)

    return {
        "calculator":is_calc
    }

def calculation_node(state:GraphState):
    question=state["messages"][-1].content.lower()
    print("using calculator node")
    try:
        result = str(eval(question))
    except Exception :
        result = "cant answer this"
    
    return {
        "result":result
    }

def answer_node(state:GraphState):
    question=state["messages"][-1].content.lower()
    if state.get("use_calculator"):
        prompt = f"""
            Question: {question}
            Calculator Result: {state.get("result")}

            Give final answer clearly.
            """
    else:
        prompt = f"""
            Answer this clearly:

            {question}
            """
        print("Using ai knowledge")
    response = llm.invoke(prompt)
    return {
        "messages": [AIMessage(content=response.content)]
    }

def route_node(state:GraphState):
    if state["calculator"]:
        return "calculator"
    return "answer"


graph = StateGraph(GraphState)

graph.add_node("decide",decision_node)
graph.add_node("answer",answer_node)
graph.add_node("calculator",calculation_node)

graph.set_entry_point("decide")

graph.add_conditional_edges(
    "decide",route_node,{"calculator","answer"}
)

graph.add_edge("calculator","answer")
graph.add_edge("calculator",END)

app = graph.compile()

while True:
        question = input("You: ")

        if question.lower() in ["exit", "quit"]:
            break

        result = app.invoke({
            "messages": [HumanMessage(content=question)]
        })

        print("AI:", result["messages"][-1].content)
        print()