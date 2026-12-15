import os
import re
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Page Configuration & Vibrant Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Vibrant App Background Accent */
    .stApp {
        background: radial-gradient(circle at 10% 10%, rgba(99, 102, 241, 0.12), transparent 35%),
                    radial-gradient(circle at 90% 15%, rgba(236, 72, 153, 0.12), transparent 35%),
                    radial-gradient(circle at 50% 90%, rgba(6, 182, 212, 0.10), transparent 40%);
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 48%, #ec4899 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        box-shadow: 0 10px 30px rgba(147, 51, 234, 0.28);
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: rgba(255, 255, 255, 0.9);
        margin: 0 0 1rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .agent-pill {
        background: rgba(255, 255, 255, 0.18);
        backdrop-filter: blur(6px);
        color: #ffffff;
        padding: 5px 13px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.28);
    }

    /* Vibrant Primary Submit Button */
    div.stFormSubmitButton > button[kind="primaryFormSubmit"],
    div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #ff512f 0%, #dd2476 50%, #8b5cf6 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: 0 6px 18px rgba(221, 36, 118, 0.35) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    div.stFormSubmitButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 24px rgba(221, 36, 118, 0.5) !important;
    }

    /* Download Button Styling */
    div.stDownloadButton > button {
        background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 14px rgba(6, 182, 212, 0.3) !important;
    }

    /* Sidebar Agent Cards */
    .agent-card {
        padding: 10px 12px;
        border-radius: 10px;
        margin-bottom: 8px;
        font-size: 0.88rem;
        line-height: 1.35;
        border-left: 4px solid;
        background: rgba(255, 255, 255, 0.04);
    }
    .card-search { border-color: #06b6d4; background: rgba(6, 182, 212, 0.10); }
    .card-reader { border-color: #10b981; background: rgba(16, 185, 129, 0.10); }
    .card-writer { border-color: #a855f7; background: rgba(168, 85, 247, 0.10); }
    .card-critic { border-color: #f59e0b; background: rgba(245, 158, 11, 0.10); }

    /* Vibrant Critic Score Badge */
    .score-card {
        background: linear-gradient(135deg, #f59e0b 0%, #ef4444 55%, #ec4899 100%);
        color: #ffffff;
        padding: 0.65rem 1rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(236, 72, 153, 0.3);
    }
    .score-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.92;
        font-weight: 700;
    }
    .score-value {
        font-size: 1.45rem;
        font-weight: 800;
        line-height: 1.2;
    }

    /* Colorful Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(128, 128, 128, 0.08);
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 9px 18px;
        border-radius: 8px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #6366f1 0%, #ec4899 100%) !important;
        color: #ffffff !important;
    }

    /* Report Container Card */
    .report-box {
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        border: 1px solid rgba(168, 85, 247, 0.28);
        background: linear-gradient(180deg, rgba(99, 102, 241, 0.05) 0%, rgba(236, 72, 153, 0.04) 100%);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def extract_text(message) -> str:
    """Safely extract clean text whether content is a str or list of content blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content).strip()


def parse_critic_score(feedback: str) -> str:
    """Extract 'X/10' score from critic output if available."""
    match = re.search(r"Score\s*:\s*(\d+(?:\.\d+)?\s*/\s*10)", feedback, re.IGNORECASE)
    return match.group(1).replace(" ", "") if match else "Reviewed"


def build_full_markdown(topic: str, state: dict) -> str:
    """Create a downloadable Markdown bundle of the entire research run."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (
        f"# Research Report: {topic}\n"
        f"*Generated on {timestamp} by Multi-Agent Research Assistant*\n\n"
        f"---\n\n"
        f"{state.get('report', '')}\n\n"
        f"---\n\n"
        f"## Critic Evaluation\n\n"
        f"{state.get('feedback', '')}\n\n"
        f"---\n\n"
        f"## Scraped Source Summaries\n\n"
        f"{state.get('scraped_content', '')}\n\n"
        f"---\n\n"
        f"## Raw Search Results\n\n"
        f"{state.get('search_results', '')}\n"
    )


def execute_pipeline_with_ui(topic: str) -> dict:
    """Run all 4 pipeline stages sequentially while updating Streamlit status live."""
    state = {"topic": topic}

    with st.status("🚀 Launching Multi-Agent Research Pipeline...", expanded=True) as status:
        # Step 1: Search Agent
        st.markdown("🟦 **Step 1/4 — Search Agent:** Querying live web sources via Tavily...")
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {"messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]}
        )
        state["search_results"] = extract_text(search_result["messages"][-1])
        st.markdown("✅ *Search results collected.*")

        # Step 2: Reader Agent
        st.markdown("🟩 **Step 2/4 — Reader Agent:** Selecting top URLs and scraping full content...")
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about {topic}, "
                        f"pick the most relevant URLs and scrape them using scrape_url for deeper content.\n\n"
                        f"Search Results:\n{state['search_results'][:3000]}",
                    )
                ]
            }
        )
        state["scraped_content"] = extract_text(reader_result["messages"][-1])
        st.markdown("✅ *Deep page scraping complete.*")

        # Step 3: Writer Chain
        st.markdown("🟪 **Step 3/4 — Writer Chain:** Synthesizing research into a structured report...")
        research_combined = (
            f"SEARCH RESULTS:\n{state['search_results']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}\n\n"
        )
        state["report"] = writer_chain.invoke(
            {"topic": topic, "research": research_combined}
        )
        st.markdown("✅ *Research report drafted.*")

        # Step 4: Critic Chain
        st.markdown("🟨 **Step 4/4 — Critic Chain:** Evaluating report quality and scoring...")
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        st.markdown("✅ *Peer critique complete.*")

        status.update(label="✨ Research pipeline finished!", state="complete", expanded=False)

    return state


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎨 Agent Architecture")
    st.markdown(
        """
        <div class="agent-card card-search">
            <strong>1. 🔍 Search Agent</strong><br>
            Gemini 3.5 Flash-Lite + Tavily API
        </div>
        <div class="agent-card card-reader">
            <strong>2. 📖 Reader Agent</strong><br>
            Gemini 3.5 Flash-Lite + BeautifulSoup
        </div>
        <div class="agent-card card-writer">
            <strong>3. ✍️ Writer Chain</strong><br>
            Groq GPT-OSS-120B (LCEL)
        </div>
        <div class="agent-card card-critic">
            <strong>4. 🧐 Critic Chain</strong><br>
            Groq GPT-OSS-120B (LCEL)
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### 🔑 API Keys")
    keys = {
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY"),
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY"),
        "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY"),
    }
    for key_name, key_val in keys.items():
        if key_val:
            st.success(f"{key_name}: Connected", icon="🟢")
        else:
            st.error(f"{key_name}: Missing in .env", icon="🔴")

    st.divider()
    st.markdown("### ✨ Quick-Start Prompts")
    sample_topics = [
        "Impact of geopolitical wars on global stock markets",
        "State of autonomous AI agents in enterprise workflows 2026",
        "Solid-state EV battery breakthroughs and commercialization timeline",
    ]
    for sample in sample_topics:
        if st.button(sample, use_container_width=True):
            st.session_state.topic_input = sample

    if st.session_state.history:
        st.divider()
        st.markdown("### 🕒 Recent Runs")
        for idx, item in enumerate(reversed(st.session_state.history)):
            label = item["topic"][:36] + ("..." if len(item["topic"]) > 36 else "")
            if st.button(f"📌 {label}", key=f"hist_{idx}", use_container_width=True):
                st.session_state.current_result = item


# ---------------------------------------------------------------------------
# Main Hero Banner & Search Bar
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🔬 Multi-Agent Research Assistant</div>
        <div class="hero-subtitle">
            Autonomous live web search, deep page scraping, structured synthesis, and AI peer critique.
        </div>
        <div class="pill-row">
            <span class="agent-pill">🔍 Tavily Live Search</span>
            <span class="agent-pill">📖 BeautifulSoup Scraper</span>
            <span class="agent-pill">✍️ Groq GPT-OSS-120B Writer</span>
            <span class="agent-pill">🧐 Automated Critic Scoring</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("research_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1.15], vertical_alignment="bottom")
    with col_input:
        topic = st.text_input(
            "Enter Your Research Topic",
            value=st.session_state.topic_input,
            placeholder="e.g., How do interest rate cuts affect tech stocks and AI infrastructure spending?",
        )
    with col_btn:
        submitted = st.form_submit_button("🚀 Research", type="primary", use_container_width=True)

if submitted:
    clean_topic = topic.strip()
    if not clean_topic:
        st.warning("Please enter a research topic before launching the agents.")
    elif not all(keys.values()):
        st.error("One or more required API keys are missing in your .env file. Check the sidebar.")
    else:
        st.session_state.topic_input = clean_topic
        try:
            result_state = execute_pipeline_with_ui(clean_topic)
            st.session_state.current_result = result_state
            st.session_state.history.append(result_state)
        except Exception as e:
            st.error(f"Pipeline execution failed: {e}")


# ---------------------------------------------------------------------------
# Results Display
# ---------------------------------------------------------------------------
result = st.session_state.current_result

if result:
    st.divider()
    score_badge = parse_critic_score(result.get("feedback", ""))

    header_col, metric_col, dl_col = st.columns([4.2, 1.3, 1.8], vertical_alignment="center")
    with header_col:
        st.subheader(f"📑 {result.get('topic', '')}")
    with metric_col:
        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-label">Critic Score</div>
                <div class="score-value">⭐ {score_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with dl_col:
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", result.get("topic", "report"))[:40].strip("_")
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=build_full_markdown(result.get("topic", "Research Report"), result),
            file_name=f"{safe_slug or 'research'}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.write("")
    tab_report, tab_critic, tab_scraped, tab_search = st.tabs(
        [
            "📄 Final Report",
            "🧐 Critic Review",
            "📖 Scraped Content",
            "🔍 Search Results",
        ]
    )

    with tab_report:
        with st.container(border=True):
            st.markdown(result.get("report", "_No report generated._"))

    with tab_critic:
        st.info("Automated quality evaluation generated by the Critic Chain:")
        st.markdown(result.get("feedback", "_No critic feedback available._"))

    with tab_scraped:
        st.caption("Extracted content from top URLs scraped by the Reader Agent:")
        st.markdown(result.get("scraped_content", "_No scraped content available._"))

    with tab_search:
        st.caption("Live web search results retrieved by the Search Agent:")
        st.markdown(result.get("search_results", "_No search results available._"))