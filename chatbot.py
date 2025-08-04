import os
from urllib.parse import urlparse
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from website_crawler import crawl_website

qa_chains = {}

def setup_qa_system(url, llm_model_name="llama3.2:1b", embedding_model_name="nomic-embed-text", reuse_index=True):
    parsed_url = urlparse(url)
    domain_name = parsed_url.netloc.replace(".", "_")
    index_path = f"faiss_index_{domain_name}"

    embeddings = OllamaEmbeddings(model=embedding_model_name)

    if reuse_index and os.path.exists(index_path):
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        raw_text = crawl_website(url)
        if isinstance(raw_text, str):
            raw_text = [raw_text]

        docs = [Document(page_content=text, metadata={"source": url}) for text in raw_text if text.strip()]
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, add_start_index=True)
        chunks = splitter.split_documents(docs)

        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(index_path)

    llm = OllamaLLM(model=llm_model_name, temperature=0.4)
    prompt = PromptTemplate.from_template("""
You are an AI assistant having a friendly and informative conversation with a user about the website content.
Use the context to answer in detail and conversational tone.

Context:
{context}

User's question:
{question}

AI Assistant's answer:
""")

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
        output_key="answer"
    )

    return qa_chain

def load_qa(url):
    if url not in qa_chains:
        qa_chains[url] = setup_qa_system(url)
    return f"System is ready for: {url}"

def ask_question(url, question):
    if url not in qa_chains:
        return "Please initialize the system first by submitting the URL.", None
    qa = qa_chains[url]
    try:
        response = qa.invoke({"question": question})
        answer = response["answer"]

        sources = ""
        if response.get("source_documents"):
            for i, doc in enumerate(response["source_documents"]):
                snippet = doc.page_content[:200].strip().replace("\n", " ")
                sources += f"\n[{i+1}] {doc.metadata.get('source', 'unknown')}: {snippet}..."

        return answer, sources.strip()
    except Exception as e:
        return f"Error: {e}", None
