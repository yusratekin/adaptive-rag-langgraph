from typing import Any, Dict

from graph.state import GraphState
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.schema import Document

web_search_tool = TavilySearchResults(k=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("----WEB SEARCH----")

    question = state["question"]

    results = web_search_tool.invoke({"query": question})
    web_results = "\n".join([r.get("content", "") for r in results])

    web_doc = Document(page_content=web_results)


    documents = [web_doc]

    return {"documents": documents, "question": question, "web_search": False}
