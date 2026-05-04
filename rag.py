import os
import asyncio
import numpy as np
from pypdf import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_core.documents import Document
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import BaseChatMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise EnvironmentError("OPENAI_API_KEY is not set.")

model_client = OpenAIChatCompletionClient(
    model="gpt-4o",
    api_key=api_key,
    temperature=0,
)

# FIX 2 — FAISS.from_texts() expects a list of text strings, NOT a filename.
# Original: vectorstore = FAISS.from_texts("RAG_practive.py", embedding)
# That would try to embed the characters of the string "RAG_practive.py".
# We now build the vectorstore lazily inside main() after chunking the PDF,
# so the embedding object is still created here for reuse.
embedding = OpenAIEmbeddings()



# Document loading

def load_docs(path: str = "data/docs.txt") -> str:
    try:
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            # FIX 3 — extract_text is a METHOD, not a property.
            # Original: `if page.extract_text:` — always True (method object is truthy)
            # Fixed: call the method with () and check if it returns content.
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text
    except Exception as e:
        return f"Error reading PDF: {e}"



# Chunking

def chunk(text: str, chunk_size: int = 300) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i : i + chunk_size]))
    return chunks


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(query: str, vectorstore: FAISS, top_k: int = 3) -> list[str]:
    """
    Use FAISS + OpenAI embeddings for real semantic retrieval.

    FIX 4 — Original `retireve()` had three compounding bugs:
      a) OpenAIEmbeddings(query) — constructor doesn't accept a query string.
         Use embedding.embed_query(query) to get the query vector.
      b) score.append(scored) stored floats, then `for doc, _ in score` tried
         to unpack them as tuples — type mismatch crash.
      c) score.sorted(...) — lists have no .sorted() method (use sorted()).
         Also called INSIDE the loop, so it sorted after iteration 1 and
         returned immediately, skipping all remaining documents.

    All replaced by a single FAISS similarity_search call which handles
    embedding + cosine search correctly and returns ranked Documents.
    """
    results = vectorstore.similarity_search(query, k=top_k)
    return [doc.page_content for doc in results]



# Agent factory

def create_agents() -> tuple[AssistantAgent, AssistantAgent, AssistantAgent]:
    # FIX 5 — Original createagent() had no `return` statement.
    # All three agents were created then silently discarded (NoneType).
    # Unpacking the call raised: TypeError: cannot unpack non-iterable NoneType.
    # Fixed: added explicit return and role-specific system prompts.

    retriever_agent = AssistantAgent(
        name="RetrieverAgent",
        model_client=model_client,
        description="Reads context chunks and identifies the most relevant passages.",
        system_message=(
            "You are a precise document retrieval specialist. "
            "Given a question and context passages, identify and quote the "
            "most relevant excerpts that directly answer the question. "
            "Do not add information not present in the context."
        ),
    )

    answer_agent = AssistantAgent(
        name="AnswerAgent",
        model_client=model_client,
        description="Synthesises a clear answer from retrieved passages.",
        system_message=(
            "You are an expert at synthesising information. "
            "Given relevant passages and a question, write a clear, concise answer "
            "using only information from the provided context. Cite the source passage "
            "for each claim. Never invent facts."
        ),
    )

    validation_agent = AssistantAgent(
        name="ValidationAgent",
        model_client=model_client,
        description="Checks the answer is grounded and complete, then approves.",
        system_message=(
            "You are a strict fact-checker. Review the answer against the context passages. "
            "Verify every claim is supported. If the answer is accurate and complete, "
            "end your message with exactly: APPROVE. "
            "Otherwise, list what needs fixing — do NOT write APPROVE until resolved."
        ),
    )

    # Explicit return so callers can unpack all three agents.
    return retriever_agent, answer_agent, validation_agent


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def main() -> None:
    pdf_path = "RAG_practice.pdf"
    text = load_docs(pdf_path)

    if not text.strip():
        print("Could not extract text — check the file path.")
        return

    chunks = chunk(text)

    # FIX 2 (continued) — Build FAISS from actual text chunks, not a filename.
    # Original: FAISS.from_texts("RAG_practive.py", embedding)
    # Fixed:    FAISS.from_texts(chunks, embedding) — a real list of strings.
    print(f"Building vector store from {len(chunks)} chunks...")
    vectorstore = FAISS.from_texts(chunks, embedding)

    query = input("Enter your query: ").strip()
    if not query:
        print("No query entered.")
        return

    # FIX 6 — Name collision: original code had both a module-level
    # `retriever = vectorstore.as_retriever()` AND a local variable
    # `retriever` from create_agents() unpacking. The function call
    # `retriever(query, docs)` would call the wrong one (LangChain retriever
    # object, not the custom function), crashing with a TypeError.
    # Fixed: renamed everything unambiguously.
    context_docs = retrieve(query, vectorstore)
    context = "\n\n".join(f"[{i+1}] {doc}" for i, doc in enumerate(context_docs))

    retriever_agent, answer_agent, validation_agent = create_agents()

    termination = TextMentionTermination("APPROVE")

    team = RoundRobinGroupChat(
        participants=[retriever_agent, answer_agent, validation_agent],
        termination_condition=termination,
        max_turns=9,
    )

    task = (
        f"Context passages:\n{context}\n\n"
        f"Question: {query}\n\n"
        "RetrieverAgent: identify the most relevant passages.\n"
        "AnswerAgent: synthesise a cited answer.\n"
        "ValidationAgent: verify grounding, then write APPROVE."
    )

    # FIX 7 + FIX 8 — Two separate bugs in the original:
    #
    # FIX 7: `result = await team.run_stream(task=task)` then `print(result)`.
    # run_stream() returns an ASYNC GENERATOR, not a result object.
    # You must consume it with `async for`. Awaiting the generator itself
    # gives you the generator object, not the content — printing it shows
    # something like <async_generator object at 0x...>.
    #
    # FIX 8: Even if you used team.run() (which does return a TaskResult),
    # printing the raw TaskResult object isn't useful. Iterate messages instead.
    #
    # Fixed: consume run_stream() with async for and print each agent message.

    print(f"\n{'─' * 60}")
    async for event in team.run_stream(task=task):
        if isinstance(event, BaseChatMessage):
            agent_name = getattr(event, "source", "Agent")
            print(f"\n[{agent_name}]\n{event.content}")
    print(f"\n{'─' * 60}")
    print("Pipeline complete.")


if __name__ == "__main__":
    asyncio.run(main())