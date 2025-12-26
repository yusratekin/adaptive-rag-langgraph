from typing import Any, Dict

from graph.chains.generation import generation_chain
from graph.state import GraphState


def generate(state: GraphState) -> Dict[str, Any]:
    print("-------GENERATING--------")
    question = state["question"]
    documents = state.get("documents") or []


    top_docs = documents[:3]
    context = "\n\n".join([d.page_content[:2000] for d in top_docs])

    generation = generation_chain.invoke(
        {"context": context, "question": question}
    )

    return {"question": question, "documents": documents, "generation": generation}
