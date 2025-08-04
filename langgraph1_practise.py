# Install required packages before running this:
# pip install langgraph langchain-huggingface langchain-ollama beautifulsoup4 requests chromadb sentence-transformers

from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from langchain_ollama import OllamaLLM
from bs4 import BeautifulSoup
import requests
from threading import Thread

# ----------- Globals for Speed -----------
GLOBAL_VECTORSTORE = None
GLOBAL_RETRIEVER = None
GLOBAL_QA = None
GLOBAL_JOBS = "Jobs not loaded yet."

# ----------- Step 0: Preload Site & Jobs -----------
def crawl_website(url: str, depth=1):
    visited = set()
    data = []

    def crawl(url, d):
        if url in visited or d > depth:
            return
        visited.add(url)
        try:
            res = requests.get(url, timeout=5)
            soup = BeautifulSoup(res.text, 'html.parser')
            data.append(soup.get_text())
            for link in soup.find_all('a', href=True):
                full_url = requests.compat.urljoin(url, link['href'])
                crawl(full_url, d + 1)
        except:
            pass

    crawl(url, 0)
    return "\n".join(data)

def preload_data():
    global GLOBAL_VECTORSTORE, GLOBAL_RETRIEVER, GLOBAL_QA, GLOBAL_JOBS
    print("⏳ Preloading content...")

    # Website vectorstore
    html = crawl_website("https://www.joshsoftware.com/")
    docs = [Document(page_content=html)]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    GLOBAL_VECTORSTORE = FAISS.from_documents(docs, embeddings)
    GLOBAL_RETRIEVER = GLOBAL_VECTORSTORE.as_retriever()
    GLOBAL_QA = RetrievalQA.from_chain_type(llm=OllamaLLM(model="llama3"), retriever=GLOBAL_RETRIEVER)

    # Job listings
    job_html = crawl_website("https://joshsoftware.app.param.ai/jobs/")
    soup = BeautifulSoup(job_html, "html.parser")
    jobs = []
    for job in soup.find_all("div", class_="job-card"):
        title = job.find("h2").text if job.find("h2") else ""
        location = job.find("span", class_="location").text if job.find("span", class_="location") else ""
        jobs.append(f"{title} - {location}")
    GLOBAL_JOBS = "\n".join(jobs) if jobs else "No jobs found."

    print("✅ Preload complete.")

# Define LangGraph State
class AppState(TypedDict, total=False):
    query: str
    intent: str
    response: str
    vectorstore: object

# ----------- Step 1: Intent Detection -----------
def detect_intent(state):
    query = state["query"].lower()
    if any(kw in query for kw in ["job", "opening", "hiring", "vacancy"]):
        state["intent"] = "job"
    elif any(kw in query for kw in ["about", "service", "contact", "company", "product", "address", "location", "where"]):
        state["intent"] = "general"
    else:
        state["intent"] = "unknown"
    return state

# ----------- Step 2A: Use Preloaded VectorStore -----------
def crawl_and_embed(state):
    state["vectorstore"] = GLOBAL_VECTORSTORE
    return state

def answer_with_vectorstore(state):
    state["response"] = GLOBAL_QA.invoke(state["query"])
    return state

# ----------- Step 2B: Use Preloaded Jobs -----------
def crawl_and_extract_jobs(state):
    state["response"] = GLOBAL_JOBS
    return state

# ----------- Step 2C: Fallback -----------
def fallback_response(state):
    state["response"] = "Sorry, I couldn't understand your question. Could you rephrase it?"
    return state

# ----------- Step 3: Build LangGraph -----------
graph = StateGraph(AppState)

# Nodes
graph.add_node("DetectIntent", detect_intent)
graph.add_node("CrawlAndEmbed", crawl_and_embed)
graph.add_node("AnswerWithVectorStore", answer_with_vectorstore)
graph.add_node("CrawlAndExtractJobs", crawl_and_extract_jobs)
graph.add_node("Fallback", fallback_response)

# Entry point
graph.set_entry_point("DetectIntent")

# Routing based on intent
graph.add_conditional_edges(
    "DetectIntent",
    lambda s: s["intent"],
    {
        "general": "CrawlAndEmbed",
        "job": "CrawlAndExtractJobs",
        "unknown": "Fallback"
    }
)

# End points
graph.add_edge("CrawlAndEmbed", "AnswerWithVectorStore")
graph.set_finish_point("AnswerWithVectorStore")
graph.set_finish_point("CrawlAndExtractJobs")
graph.set_finish_point("Fallback")

app = graph.compile()

# ----------- Step 4: Run Interactive Loop -----------
def run_query(user_query):
    state = {"query": user_query}
    final_state = app.invoke(state)
    return final_state["response"]

if __name__ == "__main__":
    preload_thread = Thread(target=preload_data)
    preload_thread.start()
    preload_thread.join()

    print("Ask me anything about the website or job openings (type 'exit' to quit):")
    while True:
        user_input = input("\nYour query: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        response = run_query(user_input)
        print("\nResponse:", response)
