import requests
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from google.cloud import firestore as fs

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

 
# ── Your deployed chroma Cloud Run service URL ──
CHROMA_SERVICE_URL = "https://rag-chroma-service-207153089508.us-central1.run.app"  


# ─────────────────────────────────────────────
#  DYNAMIC API KEY — fetched from Firestore
# ─────────────────────────────────────────────
def get_api_key_from_firestore() -> str:
    try:
        db  = fs.Client(project="innovationlab-sandbox")
        doc = db.collection("serviceKeys").document("Chroma-API-service").get()
        
        if doc.exists:
            key = doc.to_dict().get("api_key", "")
            print("[agent] API key loaded from Firestore serviceKeys/Chroma-API-service")
            return key
        
        print("[agent] WARNING: serviceKeys/Chroma-API-service document not found")
        return ""
    
    except Exception as e:
        print(f"[agent] ERROR fetching API key from Firestore: {e}")
        return ""

# Fetched once at startup
API_KEY = get_api_key_from_firestore()

#  CUSTOM RAG TOOL
#  Calls /query on the CHROMA Cloud Run service
#  Returns raw context chunks for the agent to reason over
# ─────────────────────────────────────────────────────────────
def bes_job_aid_retriever(query: str) -> str:
    """
    Retrieves relevant job aid context from the CHROMA vector store.
    Always call this tool first before answering any question about job aids.
 
    Args:
        query: The question or topic to search for in the job aid documents.
 
    Returns:
        Relevant context chunks from the job aid documents as a formatted string.
    """
    if not API_KEY:
        return ("Error: Could not load API key from Firestore.")
    try:
        response = requests.get(
            f"{CHROMA_SERVICE_URL}/query",
            params={"q": query},
            headers={"X-API-Key": API_KEY},
            timeout=30,
        )

        # Handle auth failure explicitly
        if response.status_code == 401:  
            return (
                "Error: API key rejected by RAG service. "
                "Check Firestore "
                "serviceKeys/Chroma-API-service."
            )
        # Handle server error
        if response.status_code == 500:
            return (
                "Error: Internal server error from "
                "RAG service."
            )

        # Raise remaining HTTP errors
        response.raise_for_status()
        data = response.json()
 
        chunks  = data.get("context", [])
        sources = data.get("sources", [])
        images  = data.get("images",  [])
 
        if not chunks:
            return "No relevant context found in the job aid documents."
 
        # Format chunks for the agent to reason over
        formatted_chunks = "\n\n---\n\n".join(
            f"[Chunk {i+1}]\n{chunk}"
            for i, chunk in enumerate(chunks)
        )
 
        result = f"Retrieved {len(chunks)} relevant passages:\n\n{formatted_chunks}"
 
        if sources:
            unique_sources = list(set(s for s in sources if s))
            result += f"\n\nSources: {', '.join(unique_sources)}"
 
        if images:
            image_refs = [
                f"Page {img['page']} from {img['source']}: {img['url']}"
                for img in images
            ]
            result += "\n\nRelated images:\n" + "\n".join(image_refs)
 
        return result
 
    except requests.exceptions.Timeout:
        return "Error: CHROMA service timed out. Please try again."
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to CHROMA service. Check if rag-chroma-service is running."
    except Exception as e:
        return f"Error retrieving context: {str(e)}"
 
 
# Wrap as ADK FunctionTool
rag_tool = FunctionTool(func=bes_job_aid_retriever)
 
 
#  AGENT
# ─────────────────────────────────────────────────────────────
root_agent = Agent(
    name="job_aid_agent",
    model="gemini-2.0-flash",
    description="A Job Aid assistant that retrieves context from CHROMA and answers questions.",
    instruction="""
You are a Job Aid assistant for BES.
 
STRICT RULES:
1. ALWAYS call bes_job_aid_retriever FIRST before answering any question.
2. Use ONLY the retrieved context to form your answer — do not use outside knowledge.
3. If the answer is not in the retrieved context, say clearly: "I could not find this in the job aid documents."
4. When images are returned in the context, include the image URLs in your response.
""",
    tools=[rag_tool],)