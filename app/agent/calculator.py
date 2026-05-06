from typing import Annotated, TypedDict
import asyncio
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph, add_messages

from app.core.config import settings

llm = init_chat_model(
    model="openai/gpt-oss-120b", model_provider="groq", api_key=settings.GROQ_API_KEY
)

class CalculatorState(TypedDict):
    messages : Annotated[list[AnyMessage],add_messages]


async def calculator_node(state: CalculatorState) -> CalculatorState:
    user_message = state["messages"]

    prompt = """you are a calculator agent 
      you are provided list of numbers and aslo provided operator .
      you need to perform operations on the numbers that are in list
      give output in clean format and attractive for markdown preview 
      strict rule : Avoid using latex in output
      """
    system_message = SystemMessage(prompt)

    response = await llm.ainvoke([system_message] + user_message)
    return{"messages" : [response]}


graph = StateGraph(state_schema=CalculatorState)

graph.add_node("calculator",calculator_node)

graph.add_edge(START,"calculator")
graph.add_edge("calculator",END)

workflow = graph.compile()

async def run_workflow():

    user_input = input("Enter you message  : numbers and operator : ")

    
    initial_state: CalculatorState = {"messages":[HumanMessage(content = user_input)]}

    final_state: CalculatorState = await workflow.ainvoke(initial_state)

    print(final_state["messages"][-1].content)


asyncio.run(run_workflow())