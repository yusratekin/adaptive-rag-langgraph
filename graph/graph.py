from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from graph.node_constants import RETRIEVE, GENERATE, WEBSEARCH, GRADE_DOCUMENT
from graph.state import GraphState

from graph.nodes.retrieve import retrieve
from graph.nodes.generate import generate
from graph.nodes.web_search import web_search
from graph.nodes.grade_documents import grade_documents

from graph.chains.router import question_router
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.answer_grader import answer_grader

load_dotenv()


def decide_to_generate(state: GraphState) -> str:
    print("---ASSESS GRADED DOCUMENTS---")
    if state.get("web_search"):
        print("WEBSEARCH")
        return WEBSEARCH
    return GENERATE


def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    print("CHECK HALLUCINATION")
    question = state["question"]
    documents = state.get("documents") or []
    generation = state["generation"]

    # ✅ documents listesi yerine "facts" string ver
    facts = "\n\n".join([d.page_content for d in documents]) if documents else ""

    score = hallucination_grader.invoke(
        {"documents": facts, "generation": generation}
    )

    hallucination_grade = getattr(score, "binary_score", "")
    if isinstance(hallucination_grade, str) and hallucination_grade.strip().lower() == "yes":
        print("GENERATION IS GROUNDED IN DOCUMENTS")

        score = answer_grader.invoke({"question": question, "generation": generation})
        answer_grade = getattr(score, "binary_score", "")

        if isinstance(answer_grade, str) and answer_grade.strip().lower() == "yes":
            print("GENERATION ADDRESSES QUESTION")
            return "useful"
        else:
            print("GENERATION DOES NOT ADDRESS THE QUESTION")
            return "not useful"
    else:
        print("GENERATION IS NOT GROUNDED IN DOCUMENTS")
        return "not supported"


def route_question(state: GraphState) -> str:
    print("ROUTE QUESTION")
    question = state["question"]
    source = question_router.invoke({"question": question})

    if source.datasource == "websearch":
        print("WEBSEARCH")
        return WEBSEARCH
    elif source.datasource == "vectorstore":
        return RETRIEVE

    return RETRIEVE


workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENT, grade_documents)
workflow.add_node(WEBSEARCH, web_search)
workflow.add_node(GENERATE, generate)

workflow.set_conditional_entry_point(
    route_question,
    {
        WEBSEARCH: WEBSEARCH,
        RETRIEVE: RETRIEVE,
    },
)

workflow.add_edge(RETRIEVE, GRADE_DOCUMENT)

workflow.add_conditional_edges(
    GRADE_DOCUMENT,
    decide_to_generate,
    {
        WEBSEARCH: WEBSEARCH,
        GENERATE: GENERATE,
    },
)

workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    {
        "not supported": WEBSEARCH,  # ✅ loop kırılır, yeni kanıt toplanır
        "not useful": WEBSEARCH,
        "useful": END,
    },
)

workflow.add_edge(WEBSEARCH, GENERATE)

app = workflow.compile()

# PNG export sürüme göre değişiyor:
try:
    png_bytes = app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(png_bytes)
except Exception as e:
    print("Graph PNG export not supported in this langgraph version:", e)
