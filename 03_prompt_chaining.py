from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0.7)

# create a state

class BlogState(TypedDict):

    title: str
    outline: str
    content: str

def create_outline(state: BlogState) -> BlogState:

    # fetch title
    title = state['title']

    # call llm gen outline
    prompt = f'Generate a outline for a blog on the topic - {title}. Strictly should not exceed 100 characters.'
    outline = model.invoke(prompt).content

    # update state
    state['outline'] = outline

    return state

def create_blog(state: BlogState) -> BlogState:

    title = state['title']
    outline = state['outline']

    prompt = f'Write a blog on the title - {title} using the follwing outline \n {outline}. Strictly should not exceed 100 characters.'

    content = model.invoke(prompt).content

    state['content'] = content

    return state

graph = StateGraph(BlogState)

# nodes
graph.add_node('create_outline', create_outline)
graph.add_node('create_blog', create_blog)

# edges
graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'create_blog')
graph.add_edge('create_blog', END)

workflow = graph.compile()

# execute
initial_state = {'title': 'Rise of AI in India'}

final_state = workflow.invoke(initial_state)

print(f"Title: {final_state['title']}")
print(f"Outline: {final_state['outline']}")
print(f"Content: {final_state['content']}")
