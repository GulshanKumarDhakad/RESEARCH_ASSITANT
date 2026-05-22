import gradio as gr
import os
import time
import arxiv
import requests
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore

os.environ["USER_AGENT"] = "AIResearchBot/1.0"

# ─────────────────────────────────────────────
# Global state
# ─────────────────────────────────────────────
chain = None
downloaded_papers = []


# ─────────────────────────────────────────────
# Core logic
# ─────────────────────────────────────────────

def download_papers(query: str, max_results: int, progress=gr.Progress()):
    """Search arxiv and download PDFs."""
    global downloaded_papers

    dirpath = "arxiv_papers"
    os.makedirs(dirpath, exist_ok=True)

    # Clear old papers
    for f in os.listdir(dirpath):
        if f.endswith(".pdf"):
            os.remove(os.path.join(dirpath, f))
    downloaded_papers = []

    client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=5)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    results = list(client.results(search))
    if not results:
        return "❌ No papers found for your query.", []

    log_lines = []
    for i, result in enumerate(results):
        progress((i + 1) / len(results), desc=f"Downloading {i+1}/{len(results)}")
        try:
            paper_id = result.entry_id.split("/")[-1].replace("/", "_")
            filepath = os.path.join(dirpath, f"{paper_id}.pdf")
            response = requests.get(result.pdf_url, timeout=30)
            response.raise_for_status()
            with open(filepath, "wb") as f:
                f.write(response.content)
            downloaded_papers.append({"title": result.title, "url": result.pdf_url, "id": paper_id})
            log_lines.append(f"✅ {result.title[:80]}...")
            time.sleep(3)
        except Exception as e:
            log_lines.append(f"❌ Failed: {result.title[:60]}... → {e}")

    if not downloaded_papers:
        return "❌ All downloads failed. Check your network.", []

    paper_list = [[p["id"], p["title"]] for p in downloaded_papers]
    return "\n".join(log_lines), paper_list


def build_index(model_name: str, progress=gr.Progress()):
    """Load PDFs, chunk them, embed and store in Qdrant."""
    global chain

    dirpath = "arxiv_papers"
    pdfs = [f for f in os.listdir(dirpath) if f.endswith(".pdf")]
    if not pdfs:
        return "❌ No PDFs found. Please download papers first."

    progress(0.1, desc="Loading PDFs...")
    loader = DirectoryLoader(dirpath, glob="*.pdf", loader_cls=PyPDFLoader, show_progress=False)
    papers = loader.load()
    if not papers:
        return "❌ Could not load any PDF content."

    progress(0.3, desc="Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(papers)

    # Clean empty lines
    combined = "\n".join(
        line for doc in docs
        for line in doc.page_content.splitlines()
        if line.strip()
    )
    final_chunks = splitter.split_text(combined)

    progress(0.6, desc="Creating embeddings (this may take a while)...")
    embeddings = OllamaEmbeddings(model=model_name)

    qdrant_client = QdrantClient(":memory:")

    vector_size = len(embeddings.embed_query("test"))

    qdrant_client.create_collection(
        collection_name="arxiv_papers",
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    qdrant = QdrantVectorStore(
        client=qdrant_client,
        collection_name="arxiv_papers",
        embedding=embeddings,
    )
    qdrant.add_texts(final_chunks)
    retriever = qdrant.as_retriever(search_kwargs={"k": 5})

    progress(0.9, desc="Building chain...")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful AI research assistant. "
         "Answer questions clearly and concisely based on the following research context:\n\n{context}"),
        ("human", "{question}"),
    ])

    llm = ChatOllama(model=model_name)

    chain = (
        RunnableParallel({"context": retriever, "question": RunnablePassthrough()})
        | prompt
        | llm
        | StrOutputParser()
    )

    progress(1.0, desc="Done!")
    return f"✅ Index built from {len(final_chunks)} chunks across {len(pdfs)} PDF(s). Ready to chat!"


# NEW - uses messages format for Gradio 6
def answer_question(question: str, history: list):
    if not question.strip():
        return history, ""
    if chain is None:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "⚠️ Please download papers and build the index first."})
        return history, ""
    try:
        history.append({"role": "user", "content": question})
        response = chain.invoke(question)
        history.append({"role": "assistant", "content": response})
    except Exception as e:
        history.append({"role": "assistant", "content": f"❌ Error: {str(e)}"})
    return history, ""


def clear_chat():
    return [], ""

# ─────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --surface2: #1a1a26;
    --border: #2a2a3d;
    --accent: #7c6af7;
    --accent2: #f76aab;
    --text: #e8e8f0;
    --muted: #6b6b80;
    --success: #4ade80;
    --error: #f87171;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

/* Header */
.header-box {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 8px;
    position: relative;
    overflow: hidden;
}
.header-box::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 70% 30%, rgba(124,106,247,0.15) 0%, transparent 60%),
                radial-gradient(circle at 30% 70%, rgba(247,106,171,0.1) 0%, transparent 60%);
    pointer-events: none;
}
.header-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7c6af7, #f76aab);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
    font-family: 'Syne', sans-serif !important;
}
.header-sub {
    color: var(--muted);
    font-size: 0.95rem;
    font-family: 'Space Mono', monospace !important;
    margin: 0;
}

/* Tab styling */
.tab-nav button {
    background: var(--surface) !important;
    color: var(--muted) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px 10px 0 0 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 10px 24px !important;
    transition: all 0.2s ease !important;
}
.tab-nav button.selected {
    background: var(--accent) !important;
    color: white !important;
    border-color: var(--accent) !important;
}

/* Panels */
.panel {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* Inputs */
input[type="text"], textarea, .gr-textbox textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
    font-family: 'Space Mono', monospace !important;
}
input[type="text"]:focus, textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.2) !important;
}

/* Sliders */
input[type="range"] { accent-color: var(--accent) !important; }

/* Buttons */
.gr-button-primary, button.primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    border: none !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 10px 24px !important;
    cursor: pointer !important;
    transition: opacity 0.2s ease !important;
}
.gr-button-primary:hover, button.primary:hover { opacity: 0.88 !important; }

button.secondary {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}

/* Chatbot */
.chatbot {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
.chatbot .message.user {
    background: linear-gradient(135deg, rgba(124,106,247,0.3), rgba(124,106,247,0.1)) !important;
    border: 1px solid rgba(124,106,247,0.4) !important;
    border-radius: 12px 12px 2px 12px !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}
.chatbot .message.bot {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px 12px 12px 12px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.88rem !important;
    line-height: 1.7 !important;
}

/* Labels */
label span, .gr-form label {
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}

/* Dataframe */
.gr-dataframe table {
    background: var(--surface2) !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.82rem !important;
}
.gr-dataframe th {
    background: var(--border) !important;
    color: var(--accent) !important;
}

/* Textbox output */
.output-text {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 12px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.82rem !important;
    color: var(--text) !important;
    white-space: pre-wrap !important;
}

/* Status indicator */
.status-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-family: 'Space Mono', monospace;
    background: rgba(124,106,247,0.15);
    border: 1px solid rgba(124,106,247,0.4);
    color: var(--accent);
}
"""

with gr.Blocks(title="AI Research Bot") as demo:

    # Header
    gr.HTML("""
    <div class="header-box">
        <p class="header-title">🔭 AI Research Bot</p>
        <p class="header-sub">// Search · Download · Index · Ask — arxiv-powered RAG pipeline</p>
    </div>
    """)

    with gr.Tabs():

        # ── Tab 1: Download Papers ──────────────────────────
        with gr.Tab("📥 Download Papers"):
            with gr.Row():
                with gr.Column(scale=2):
                    query_input = gr.Textbox(
                        label="Search Query",
                        placeholder="e.g. Large Language Models, RAG, Diffusion Models...",
                        lines=1,
                    )
                with gr.Column(scale=1):
                    max_results = gr.Slider(
                        label="Number of Papers",
                        minimum=1, maximum=15, value=5, step=1,
                    )

            download_btn = gr.Button("🚀 Search & Download", variant="primary")

            with gr.Row():
                with gr.Column():
                    download_log = gr.Textbox(
                        label="Download Log",
                        lines=8,
                        interactive=False,
                        placeholder="Logs will appear here...",
                    )
                with gr.Column():
                    papers_table = gr.Dataframe(
                        headers=["Paper ID", "Title"],
                        label="Downloaded Papers",
                        interactive=False,
                        wrap=True,
                    )

            download_btn.click(
                fn=download_papers,
                inputs=[query_input, max_results],
                outputs=[download_log, papers_table],
            )

        # ── Tab 2: Build Index ──────────────────────────────
        with gr.Tab("⚙️ Build Index"):
            gr.HTML("<p style='color:#6b6b80;font-family:Space Mono,monospace;font-size:0.85rem;'>Configure your Ollama model and build the vector index from downloaded papers.</p>")

            with gr.Row():
                model_input = gr.Textbox(
                    label="Ollama Model Name",
                    value="llama2:7b-chat",
                    placeholder="e.g. llama3, mistral, gemma2...",
                    scale=2,
                )
                build_btn = gr.Button("🔨 Build Index", variant="primary", scale=1)

            index_status = gr.Textbox(
                label="Index Status",
                lines=4,
                interactive=False,
                placeholder="Status will appear here after building...",
            )

            gr.HTML("""
            <div style='margin-top:16px;padding:16px;background:#12121a;border:1px solid #2a2a3d;border-radius:10px;'>
                <p style='color:#6b6b80;font-family:Space Mono,monospace;font-size:0.78rem;margin:0 0 6px 0;'>💡 TIPS</p>
                <p style='color:#e8e8f0;font-family:Space Mono,monospace;font-size:0.8rem;margin:0;line-height:1.8;'>
                • Run <code style='color:#7c6af7;'>ollama list</code> to see available models<br>
                • Run <code style='color:#7c6af7;'>ollama pull llama3</code> to download a model<br>
                • Building index may take 1–5 minutes depending on model & papers<br>
                • Index is built in-memory — rebuild after restarting the app
                </p>
            </div>
            """)

            build_btn.click(
                fn=build_index,
                inputs=[model_input],
                outputs=[index_status],
            )

        # ── Tab 3: Ask Questions ───────────────────────────
        with gr.Tab("💬 Ask Questions"):
            chatbot = gr.Chatbot(
                label="Research Assistant",
                height=450,
            )

            with gr.Row():
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="What are the main findings? Summarize the methodology...",
                    lines=2,
                    scale=5,
                )
                with gr.Column(scale=1):
                    ask_btn = gr.Button("Ask ➤", variant="primary")
                    clear_btn = gr.Button("Clear 🗑", variant="secondary")

            gr.HTML("""
            <div style='margin-top:12px;padding:12px 16px;background:#12121a;border:1px solid #2a2a3d;border-radius:10px;'>
                <p style='color:#6b6b80;font-family:Space Mono,monospace;font-size:0.78rem;margin:0;'>
                💡 Try: "Summarize the key findings" · "What methods are used?" · "Compare the approaches" · "What datasets were used?"
                </p>
            </div>
            """)

            ask_btn.click(
                fn=answer_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, question_input],
            )
            question_input.submit(
                fn=answer_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, question_input],
            )
            clear_btn.click(
                fn=clear_chat,
                outputs=[chatbot, question_input],
            )

        # ── Tab 4: How to Use ──────────────────────────────
        with gr.Tab("📖 How to Use"):
            gr.HTML("""
            <div style='padding:24px;font-family:Space Mono,monospace;line-height:2;color:#e8e8f0;'>
                <h2 style='color:#7c6af7;font-family:Syne,sans-serif;'>Getting Started</h2>
                <ol style='color:#e8e8f0;font-size:0.88rem;'>
                    <li><strong style='color:#f76aab;'>Install dependencies</strong><br>
                        <code style='background:#1a1a26;padding:4px 10px;border-radius:6px;display:inline-block;margin:4px 0;'>
                        pip install gradio arxiv requests langchain langchain-community langchain-ollama langchain-qdrant qdrant-client pypdf
                        </code>
                    </li>
                    <li style='margin-top:16px;'><strong style='color:#f76aab;'>Install & start Ollama</strong><br>
                        <code style='background:#1a1a26;padding:4px 10px;border-radius:6px;display:inline-block;margin:4px 0;'>
                        ollama pull llama3 &amp;&amp; ollama serve
                        </code>
                    </li>
                    <li style='margin-top:16px;'><strong style='color:#f76aab;'>Download Papers tab</strong> — Enter a topic and download arxiv PDFs</li>
                    <li style='margin-top:16px;'><strong style='color:#f76aab;'>Build Index tab</strong> — Enter your model name and build the vector index</li>
                    <li style='margin-top:16px;'><strong style='color:#f76aab;'>Ask Questions tab</strong> — Chat with your research papers!</li>
                </ol>
            </div>
            """)

if __name__ == "__main__":
    demo.launch(share=False, server_port=7860,css=custom_css)