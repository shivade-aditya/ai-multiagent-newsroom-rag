import json
import os
import chromadb
import feedparser
import requests
import resend
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from typing import TypedDict, List
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END

load_dotenv()

# --- EXISTING SETUP & TOOLS REMAIN SAME ---
RECIPIENT_EMAIL = "aditya.shivade3004@gmail.com"
resend.api_key = os.getenv("RESEND_API_KEY")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

chroma_client = chromadb.HttpClient(host="localhost", port=8000)
collection = chroma_client.get_or_create_collection(name="news_chunks")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="openai/gpt-oss-120b",
    temperature=0.2,
)

#agent tool

@tool
def scrape_and_index_rss_feed(feed_url: str) -> str:
    """Scrapes news articles from an RSS feed URL, chunks full text, and indexes unique items into ChromaDB."""
    try:
        res = requests.get(feed_url, headers=HEADERS, timeout=10)
        feed = feedparser.parse(res.content)
        indexed_count = 0

        for entry in feed.entries[:5]:
            article_url = getattr(entry, "link", None)
            title = getattr(entry, "title", "No Title")

            if not article_url:
                continue

            page_res = requests.get(article_url, headers=HEADERS, timeout=8)
            if page_res.status_code != 200:
                continue

            soup = BeautifulSoup(page_res.content, "html.parser")
            for el in soup(["script", "style", "nav", "footer", "header"]):
                el.decompose()

            paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
            full_text = " ".join([p for p in paragraphs if len(p) > 30])

            if not full_text or len(full_text) < 200:
                continue

            if collection.count() > 0:
                existing = collection.query(query_texts=[full_text[:300]], n_results=1)
                if existing["distances"] and existing["distances"][0] and existing["distances"][0][0] < 0.15:
                    continue

            chunks = text_splitter.split_text(full_text)
            chunk_ids = [f"{article_url}#chunk_{i}" for i in range(len(chunks))]
            chunk_metadatas = [{"title": title, "link": article_url, "chunk_index": i} for i in range(len(chunks))]

            collection.add(ids=chunk_ids, documents=chunks, metadatas=chunk_metadatas)
            indexed_count += 1

        return f"Indexed {indexed_count} articles from {feed_url}."
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def retrieve_context_chunks(query: str) -> str:
    """Retrieves top relevant article passages from ChromaDB vector database."""
    try:
        results = collection.query(query_texts=[query], n_results=8)
        if not results["documents"] or not results["documents"][0]:
            return "No relevant articles found."
        return json.dumps(results["documents"][0])
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def send_email_digest(html_content: str) -> str:
    """Sends an HTML formatted daily email newsletter via Resend API."""
    try:
        params = {
            "from": "TOI Deep Digest <onboarding@resend.dev>",
            "to": [RECIPIENT_EMAIL],
            "subject": "🤖 Critic-Approved News Digest | AI Multi-Agent System",
            "html": f"""
            <html>
              <body style="font-family: Arial, sans-serif; padding: 20px; color: #111; max-width: 650px; margin: auto;">
                <h2 style="color: #222;">Daily AI Multi-Agent News Briefing</h2>
                <hr style="border: 0; border-top: 1px solid #ddd; margin-bottom: 20px;"/>
                {html_content}
              </body>
            </html>
            """,
        }
        email = resend.Emails.send(params)
        return f"Email sent successfully with Message ID: {email['id']}"
    except Exception as e:
        return f"Failed to send email: {str(e)}"


#exntended agent state schema

class AgentState(TypedDict):
    research_data: str
    retrieved_chunks: str
    newsletter_html: str
    critic_feedback: str  # Stores suggestions if draft is rejected
    critic_approved: bool # Flag for router conditional edge
    revision_count: int   # Prevents infinite revision loops
    status: str


#agent nodes

def researcher_node(state: AgentState):
    """RESEARCHER AGENT: Ingests feeds and queries vector chunks."""
    print("\n[1. Researcher Agent] Ingesting feeds and fetching vector context...")
    
    feeds = [
        "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
        "https://timesofindia.indiatimes.com/rssfeeds/66949542.cms",
        "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms",
    ]

    for f in feeds:
        scrape_and_index_rss_feed.invoke({"feed_url": f})

    chunks = retrieve_context_chunks.invoke({"query": "top breaking technology business news stories"})

    return {
        "retrieved_chunks": chunks,
        "revision_count": 0,
        "status": "research_complete",
    }


def editor_node(state: AgentState):
    """EDITOR AGENT: Drafts or revises HTML briefing based on feedback."""
    revision = state.get("revision_count", 0) + 1
    feedback = state.get("critic_feedback", "")
    
    if feedback:
        print(f"\n[2. Editor Agent] Revising HTML draft based on Critic Feedback (Iteration {revision})...")
    else:
        print("\n[2. Editor Agent] Drafting initial HTML newsletter briefing...")

    chunks = state.get("retrieved_chunks", "[]")

    prompt = SystemMessage(content="""
    You are a Senior Executive Editor. Synthesize the provided news context into a daily briefing.

    Instructions:
    1. Select the top 3 most important stories from the context.
    2. Format the response strictly as valid HTML inside <div> tags (no ```html wrappers).
    3. For each story include:
       - A descriptive hyperlinked title.
       - A 2-sentence executive summary.
       - 3 detailed bullet takeaways with specific facts/data.
    """)

    user_content = f"RETRIEVED CONTEXT:\n{chunks}"
    if feedback:
        user_content += f"\n\n--- PREVIOUS DRAFT CRITIC FEEDBACK (FIX THESE ISSUES) ---\n{feedback}"

    response = llm.invoke([prompt, HumanMessage(content=user_content)])

    return {
        "newsletter_html": response.content,
        "revision_count": revision,
        "status": "editorial_drafted",
    }


def critic_node(state: AgentState):
    """CRITIC AGENT: Audits HTML draft quality, formatting, and factual grounding."""
    print("\n[3. Critic Agent] Auditing newsletter draft quality...")
    
    draft = state.get("newsletter_html", "")
    chunks = state.get("retrieved_chunks", "[]")
    revisions = state.get("revision_count", 1)

    # Infinite loop safeguard: Max 2 revisions allowed
    if revisions >= 3:
        print("[3. Critic Agent] Max revisions reached. Forcing approval.")
        return {"critic_approved": True, "critic_feedback": "Approved under max revision override."}

    critic_prompt = SystemMessage(content="""
    You are a Quality Assurance Critic evaluating a news briefing.
    Review the draft against these 3 criteria:
    1. Valid HTML: Must be valid HTML code without markdown code fence blocks (```html).
    2. Story Count: Contains exactly 3 top news stories with key takeaways.
    3. Accuracy: Statements align with provided context chunks.

    Respond ONLY in valid JSON format:
    {
       "approved": true or false,
       "feedback": "Specific feedback listing fixes if approved is false, or 'Looks good' if true."
    }
    """)

    user_content = f"DRAFT TO EVALUATE:\n{draft}\n\nORIGINAL CONTEXT:\n{chunks}"
    response = llm.invoke([critic_prompt, HumanMessage(content=user_content)])

    try:
        #extract json response clean
        cleaned_res = response.content.replace("```json", "").replace("```", "").strip()
        eval_result = json.loads(cleaned_res)
        is_approved = eval_result.get("approved", False)
        fb = eval_result.get("feedback", "")
    except Exception:
        #fallback if evaluation parsing fails
        is_approved = True
        fb = "Parsing fallback: auto-approved."

    if is_approved:
        print("✅ [3. Critic Agent] Draft APPROVED!")
    else:
        print(f"❌ [3. Critic Agent] Draft REJECTED! Feedback: {fb}")

    return {
        "critic_approved": is_approved,
        "critic_feedback": fb,
        "status": "review_complete",
    }


def publisher_node(state: AgentState):
    """PUBLISHER AGENT: Dispatches email via Resend tool."""
    print("\n[4. Publisher Agent] Executing Resend API tool to dispatch email...")
    
    html_content = state.get("newsletter_html", "")
    result = send_email_digest.invoke({"html_content": html_content})
    print(f"[4. Publisher Agent] Tool Output: {result}")

    return {"status": "published"}


#critic evaluation

def route_critic_decision(state: AgentState):
    """Router function determining next node based on Critic evaluation."""
    if state.get("critic_approved", False):
        return "publisher"
    return "editor"


#langgraph flow

workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("researcher", researcher_node)
workflow.add_node("editor", editor_node)
workflow.add_node("critic", critic_node)
workflow.add_node("publisher", publisher_node)

#setting static edges
workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "editor")
workflow.add_edge("editor", "critic")

# setting conditional edge (critic -> publisher or critic -> editor)
workflow.add_conditional_edges(
    "critic",
    route_critic_decision,
    {
        "publisher": "publisher",
        "editor": "editor",
    }
)

workflow.add_edge("publisher", END)

# Compile Graph
app = workflow.compile()

if __name__ == "__main__":
    print("🚀 Starting Critic-Refined Multi-Agent Workflow...")
    app.invoke({
        "research_data": "",
        "retrieved_chunks": "",
        "newsletter_html": "",
        "critic_feedback": "",
        "critic_approved": False,
        "revision_count": 0,
        "status": "started",
    })
    print("\n✅ Workflow Completed!")