from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# Create a chat model instance using the Anthropic API
model = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0.7)

# Define the state for our workflow: 
# Would like to create a workflow that takes in a batsman's runs, fours, sixes and balls faced and then calculates the strike rate, boundary percentage, and ball per boundary for that batsman with summary.
class BatsmanState(TypedDict):
    """State for the batsman workflow"""
    batsman_name: str
    runs: int
    fours: int
    sixes: int
    balls_faced: int

    strike_rate: float
    boundary_percentage: float
    ball_per_boundary: float
    summary: str

def calculate_strike_rate(state: BatsmanState):
    """Calculate the strike rate of the batsman and update the state"""
    runs = state['runs']
    balls_faced = state['balls_faced']

    strike_rate = (runs/balls_faced)*100

    strike_rate = round(strike_rate, 2)

    return {'strike_rate': strike_rate}

def calculate_boundary_percentage(state: BatsmanState):
    """Calculate the boundary percentage of the batsman and update the state"""
    runs = state['runs']
    fours = state['fours']
    sixes = state['sixes']

    boundary_runs = (fours*4) + (sixes*6)

    boundary_percentage = (boundary_runs/runs)*100

    boundary_percentage = round(boundary_percentage, 2)

    return {'boundary_percentage': boundary_percentage}

def calculate_ball_per_boundary(state: BatsmanState):
    """Calculate the ball per boundary of the batsman and update the state"""
    balls_faced = state['balls_faced']
    fours = state['fours']
    sixes = state['sixes']

    total_boundaries = fours + sixes
    
    if total_boundaries == 0:
        ball_per_boundary = float('inf')
    else:
        ball_per_boundary = balls_faced/total_boundaries
        ball_per_boundary = round(ball_per_boundary, 2)
    
    return {'ball_per_boundary': ball_per_boundary}

def generate_summary(state: BatsmanState):
    """Generate a summary for the batsman based on the calculated metrics and update the state"""
    batsman_name = state['batsman_name']
    runs = state['runs']
    strike_rate = state['strike_rate']
    boundary_percentage = state['boundary_percentage']
    ball_per_boundary = state['ball_per_boundary']

    prompt = f"""Generate a summary for a batsman whose name is {batsman_name} and who scored {runs} runs with a strike rate of {strike_rate}, boundary percentage of {boundary_percentage} and ball per boundary of {ball_per_boundary}. The summary should be concise but explanatory and should not exceed 500 characters."""

    summary = model.invoke(prompt).content

    return {'summary': summary}

# Create a state graph for the batsman workflow
graph = StateGraph(BatsmanState)

# Add nodes to the graph
graph.add_node('calculate_strike_rate', calculate_strike_rate)
graph.add_node('calculate_boundary_percentage', calculate_boundary_percentage)
graph.add_node('calculate_ball_per_boundary', calculate_ball_per_boundary)
graph.add_node('generate_summary', generate_summary)

# Add edges to the graph
graph.add_edge(START, 'calculate_strike_rate')
graph.add_edge(START, 'calculate_boundary_percentage')
graph.add_edge(START, 'calculate_ball_per_boundary')

graph.add_edge('calculate_strike_rate', 'generate_summary')
graph.add_edge('calculate_boundary_percentage', 'generate_summary')
graph.add_edge('calculate_ball_per_boundary', 'generate_summary')

graph.add_edge('generate_summary', END)

# Compile the graph into a workflow
workflow = graph.compile()

print("Workflow compiled successfully!", "\n")
print("Trying to print workflow graph...", "\n")


# Execute the workflow with an initial state
# Take initial input for the batsman stats from the user via terminal and pass it as initial state to the workflow as input from user through terminal
batsman_name = input("Enter the name of the batsman: ")
runs = int(input("Enter the runs scored by the batsman: "))
fours = int(input("Enter the number of fours hit by the batsman: "))
sixes = int(input("Enter the number of sixes hit by the batsman: "))
balls_faced = int(input("Enter the number of balls faced by the batsman: "))

initial_state = {
    'batsman_name': batsman_name,
    'runs': runs,
    'fours': fours,
    'sixes': sixes,
    'balls_faced': balls_faced,
    'strike_rate': 0.0,
    'boundary_percentage': 0.0,
    'ball_per_boundary': 0.0,
    'summary': ''
}

final_state = workflow.invoke(initial_state)


# print("Final State:", final_state)
print("Summary:", final_state['summary'])
