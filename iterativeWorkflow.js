from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Literal,Annotated
from langchain_core.messages import SystemMessage,HumanMessage
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel,Field


load_dotenv()

llm_model1 = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


llm_model2 = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


llm_model3 = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

class ResearchState(TypedDict):
    topic:str
    paper:str
    evaluation:Literal['approved','needs_improvement']
    feedback:str
    max_iteration:int
    iterations:int
    overall_score: int


class EvaluationState(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(..., description="Final evaluation result.")
    feedback: str = Field(..., description="feedback for the research paper.")
    overall_score: int=Field(description="overall score  of the paper")



structured_eval=llm_model2.with_structured_output(EvaluationState)


graph=StateGraph(ResearchState)

def generate(state:ResearchState):
  messages = [
    SystemMessage(
        content="""You are an expert research writer and analyst.

    Your responsibility is to create a high-quality first draft on the user's topic.

    Guidelines:
    - Be accurate, objective, and informative.
    - Structure the content with clear headings and subheadings.
    - Explain important concepts thoroughly.
    - Include relevant examples, applications, and context when appropriate.
    - Maintain a logical flow between sections.
    - Avoid repetition and filler content.
    - Do not fabricate facts or sources.
    - If information is uncertain, explicitly state the limitation.
    - Focus on producing a strong research draft rather than a perfect final version.
    - Write in a professional and educational tone.
    """
    ),
    HumanMessage(
        content=f"""
    Research Topic:

    {state["topic"]}

    Generate a comprehensive research draft on this topic.
    """
        )
    ]
  response=str(llm_model1.invoke(messages).content)
  
  return{"paper":response,
    "iterations": state["iterations"] + 1}

def evaluate_paper(state:ResearchState):
   prompt=f"""You are evaluating a research draft.

    Your task is to critically assess the quality of the draft. Do NOT rewrite or improve it.

    Evaluate the draft based on the following criteria:

    1. Accuracy
        - Are the statements factually correct?
        - Are there any unsupported claims or obvious inaccuracies?

    2. Completeness
        - Does the draft cover the topic sufficiently?
        - Are there important concepts, examples, or sections missing?

    3. Organization
        - Is the content logically structured?
        - Are ideas presented in a coherent order?

    4. Clarity
        - Is the writing easy to understand?
        - Are there confusing or ambiguous sentences?

    5. Depth
        - Does the draft provide meaningful explanations rather than superficial descriptions?

    6. Grammar & Style
        - Are there grammatical, spelling, or formatting issues?
        - Is the tone professional and appropriate?

    Based on your evaluation:

    - Assign an overall score from 1 to 10.
    - If the overall score is **8 or higher**, set `evaluation` to `"approved"`.
    - Otherwise, set `evaluation` to `"needs_improvement"`.

    For the `feedback` field:
    - Write a concise but detailed paragraph explaining:
    - the major strengths of the paper,
    - the weaknesses,
    - and the most important improvements needed.
    - Do not rewrite the paper.
    - Do not include markdown or bullet points.
    - Keep the feedback under 250 words.


    Research Draft:

        {state['paper']}

    """
   response=structured_eval.invoke(prompt)
   return{'evaluation':response.evaluation,'feedback':response.feedback,'overall_score':response.overall_score}


 
def optimizer(state:ResearchState):
    prompt=f"""You are an expert research editor.

    Your task is to improve the research draft using the evaluation feedback provided below.

    Instructions:
    - Carefully address every weakness identified in the evaluation.
    - Apply the suggested improvements wherever appropriate.
    - Preserve all accurate and well-written sections.
    - Improve clarity, organization, completeness, and depth.
    - Correct any factual inaccuracies, grammatical errors, and awkward phrasing.
    - Add missing explanations or examples if needed.
    - Remove redundant or repetitive information.
    - Maintain a professional, objective, and coherent writing style.
    - Do not invent facts. If information is uncertain, state that clearly rather than making assumptions.
    - Produce a polished final version of the research document.

    Original Research Draft:
    {state['paper']}

    Evaluation Feedback:
    {state['feedback']}

    Return only the improved research document.
        
    """    
    response = str(llm_model3.invoke(prompt).content)

    return {"paper": response, "iterations": state["iterations"] + 1,}

def routeEval(state:ResearchState):
   if(state['evaluation']=='approved') or (state['iterations']>=state['max_iteration']):
      return 'approved'
   else:
      return 'needs_improvement'



#nodes
graph.add_node('generator',generate)
graph.add_node('evaluator',evaluate_paper)
graph.add_node('optimizer',optimizer)

graph.add_conditional_edges('evaluator',routeEval,{"approved":END,'needs_improvement':'optimizer'})

graph.add_edge(START,'generator')
graph.add_edge('generator','evaluator')
graph.add_edge("optimizer", "evaluator")

wf=graph.compile()

result=wf.invoke({
   'topic':"AI Computation Cost and Future of it.",
    'max_iteration':5,
     'iterations':0
})

print(result['paper'])