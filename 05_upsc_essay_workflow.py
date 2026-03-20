"""
Build the UPSC essay evaluator who evaluate the language quality of the following essay and provide a feedback and assign a score out of 10 
"""

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic
from langsmith import evaluation
from pydantic import BaseModel, Field
import operator
from dotenv import load_dotenv

load_dotenv()

# Create a chat model instance using the Anthropic API
model = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0.8)

# Evaluation schema for the essay evaluation
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Feedback on the language quality of the essay")
    score: int = Field(description="Score assigned to the essay out of 10", ge=0, le=10)

# Bind the schema to the model
structured_model = model.with_structured_output(EvaluationSchema)

# Define the state for our workflow
class EssayState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float


def evaluate_language(state: EssayState):
    """Evaluate the language quality of the essay and update the state with feedback and score"""

    prompt = f'Evaluate the language quality of the following essay and provide a feedback and assign a score out of 10 \n {state["essay"]}'
    output = structured_model.invoke(prompt)
    return {'language_feedback': output.feedback, 'individual_scores': [output.score]}


def evaluate_analysis(state: EssayState):
    """Evaluate the depth of analysis of the essay and update the state with feedback and score"""

    prompt = f'Evaluate the depth of analysis of the following essay and provide a feedback and assign a score out of 10 \n {state["essay"]}'
    output = structured_model.invoke(prompt)

    return {'analysis_feedback': output.feedback, 'individual_scores': [output.score]}

def evaluate_through_clarity(state: EssayState):
    """Evaluate the clarity of thought of the essay and update the state with feedback and score"""

    prompt = f'Evaluate the clarity of thought of the following essay and provide a feedback and assign a score out of 10 \n {state["essay"]}'
    output = structured_model.invoke(prompt)

    return {'clarity_feedback': output.feedback, 'individual_scores': [output.score]}

def final_essay_evaluation(state: EssayState):
    essay = state['essay']

    prompt = f'Based on the following feedbacks create a summarized feedback \n language feedback - {state["language_feedback"]} \n depth of analysis feedback - {state["analysis_feedback"]} \n clarity of thought feedback - {state["clarity_feedback"]}'
    overall_feedback = model.invoke(prompt).content

    # avg calculate
    avg_score = sum(state['individual_scores'])/len(state['individual_scores'])

    return {'overall_feedback': overall_feedback, 'avg_score': avg_score}
    
# create our graph
graph = StateGraph(EssayState)

# add nodes
graph.add_node('evaluate_language', evaluate_language)
graph.add_node('evaluate_analysis', evaluate_analysis)
graph.add_node('evaluate_through_clarity', evaluate_through_clarity)
graph.add_node('final_essay_evaluation', final_essay_evaluation)

# Add edegs
graph.add_edge(START, 'evaluate_language')
graph.add_edge(START, 'evaluate_analysis')
graph.add_edge(START, 'evaluate_through_clarity')

graph.add_edge('evaluate_language', 'final_essay_evaluation')
graph.add_edge('evaluate_analysis', 'final_essay_evaluation')
graph.add_edge('evaluate_through_clarity', 'final_essay_evaluation')

graph.add_edge('final_essay_evaluation', END)

# compile the graph into a workflow
workflow = graph.compile()

# execute

# Take input from user via terminal and pass it as initial state to the workflow
# user_input = input("Please enter your essay so that it can be evaluated: ")
user_input = """India in the Age of AI
As the world enters a transformative era defined by artificial intelligence (AI), India stands at a critical juncture — one where it can either emerge as a global leader in AI innovation or risk falling behind in the technology race. The age of AI brings with it immense promise as well as unprecedented challenges, and how India navigates this landscape will shape its socio-economic and geopolitical future.

India's strengths in the AI domain are rooted in its vast pool of skilled engineers, a thriving IT industry, and a growing startup ecosystem. With over 5 million STEM graduates annually and a burgeoning base of AI researchers, India possesses the intellectual capital required to build cutting-edge AI systems. Institutions like IITs, IIITs, and IISc have begun fostering AI research, while private players such as TCS, Infosys, and Wipro are integrating AI into their global services. In 2020, the government launched the National AI Strategy (AI for All) with a focus on inclusive growth, aiming to leverage AI in healthcare, agriculture, education, and smart mobility.

One of the most promising applications of AI in India lies in agriculture, where predictive analytics can guide farmers on optimal sowing times, weather forecasts, and pest control. In healthcare, AI-powered diagnostics can help address India’s doctor-patient ratio crisis, particularly in rural areas. Educational platforms are increasingly using AI to personalize learning paths, while smart governance tools are helping improve public service delivery and fraud detection.

However, the path to AI-led growth is riddled with challenges. Chief among them is the digital divide. While metropolitan cities may embrace AI-driven solutions, rural India continues to struggle with basic internet access and digital literacy. The risk of job displacement due to automation also looms large, especially for low-skilled workers. Without effective skilling and re-skilling programs, AI could exacerbate existing socio-economic inequalities.

Another pressing concern is data privacy and ethics. As AI systems rely heavily on vast datasets, ensuring that personal data is used transparently and responsibly becomes vital. India is still shaping its data protection laws, and in the absence of a strong regulatory framework, AI systems may risk misuse or bias.

To harness AI responsibly, India must adopt a multi-stakeholder approach involving the government, academia, industry, and civil society. Policies should promote open datasets, encourage responsible innovation, and ensure ethical AI practices. There is also a need for international collaboration, particularly with countries leading in AI research, to gain strategic advantage and ensure interoperability in global systems.

India’s demographic dividend, when paired with responsible AI adoption, can unlock massive economic growth, improve governance, and uplift marginalized communities. But this vision will only materialize if AI is seen not merely as a tool for automation, but as an enabler of human-centered development.

In conclusion, India in the age of AI is a story in the making — one of opportunity, responsibility, and transformation. The decisions we make today will not just determine India’s AI trajectory, but also its future as an inclusive, equitable, and innovation-driven society."""
initial_state = {
    'essay': user_input
}   

final_state = workflow.invoke(initial_state)

print("Final Feedback:", final_state['overall_feedback'], "\n")
print("Average Score:", final_state['avg_score'], "\n")
print("Language Feedback:", final_state['language_feedback'], "\n")
print("Analysis Feedback:", final_state['analysis_feedback'], "\n")
print("Clarity Feedback:", final_state['clarity_feedback'], "\n")


