# 🔬 Autonomous Multi-Agent Research Assistant
**Built with LangChain • Google Gemini • Groq • Tavily Search • BeautifulSoup • Streamlit**

An end-to-end, autonomous multi-agent AI research system that searches the live internet, scrapes primary web sources, synthesizes structured research reports, and performs automated peer-review scoring—accessible through both an interactive **Streamlit web dashboard** and a **CLI pipeline**.

---

## 📸 Application Screenshots

### 1. Research Dashboard & Live Multi-Agent Execution
![Multi-Agent Research Assistant UI](demonstration/1.png)

### 2. Generated Research Report, Critic Score & Source Inspection
![Generated Report and Critic Review](demonstration/2.png)

---

## 📖 Deep Dive: What This Project Does

Unlike standard single-prompt chatbots that rely solely on static training memory, this system orchestrates **four specialized AI agents and LCEL chains** working sequentially over a shared research state:

```text
[User Research Topic]
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Search Agent (Gemini 3.5 Flash-Lite + Tavily API)        │
│    Queries live web sources and extracts Titles, URLs,      │
│    and Snippets via the custom @tool `web_search`.          │
└───────────────────────────┬─────────────────────────────────┘
                            │ state["search_results"]
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Reader Agent (Gemini 3.5 Flash-Lite + BeautifulSoup4)    │
│    Selects top relevant URLs and extracts clean page text   │
│    via the custom @tool `scrape_url` (strips HTML noise).   │
└───────────────────────────┬─────────────────────────────────┘
                            │ state["scraped_content"]
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Writer Chain (LCEL + Groq `openai/gpt-oss-120b`)          │
│    Synthesizes search snippets + scraped articles into a    │
│    structured report (Intro, Key Findings, Conclusion,      │
│    and verified Source URLs).                               │
└───────────────────────────┬─────────────────────────────────┘
                            │ state["report"]
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Critic Chain (LCEL + Groq `openai/gpt-oss-120b`)          │
│    Evaluates report quality like a senior reviewer,         │
│    outputting a Score (X/10), Strengths, Improvements,      │
│    and a one-line verdict.                                  │
└───────────────────────────┬─────────────────────────────────┘
                            │ state["feedback"]
                            ▼
         [Interactive Streamlit UI / CLI Output + .md Export]
```

### Core Architectural Highlights

* **Hybrid Multi-LLM Routing (`agents.py`):**
  * **Tool-Calling ReAct Agents (`gemini-3.5-flash-lite`):** Handles fast function-calling loops for live web search and URL scraping.
  * **High-Reasoning Synthesis & Critique (`openai/gpt-oss-120b` on Groq):** Uses LangChain Expression Language (`prompt | llm | StrOutputParser()`) with parsed reasoning effort to draft comprehensive reports and run strict quality evaluations.
* **Custom LangChain Tools (`tools.py`):**
  * `web_search`: Connects to the **Tavily Search API** (`max_results=5`) to retrieve current, reliable web sources with titles, URLs, and content snippets.
  * `scrape_url`: Uses `requests` and `BeautifulSoup4` to fetch full web pages, strip non-content tags (`<script>`, `<style>`, `<nav>`, `<footer>`), and return clean readable text.
* **Dual Execution Interfaces:**
  * **Web Application (`app.py`):** Vibrant Streamlit interface featuring real-time step-by-step execution status (`st.status`), an automated **Critic Score** badge, a 4-tab inspection workspace (*Final Report*, *Critic Review*, *Scraped Content*, *Search Results*), `.env` API key health indicators, one-click sample prompts, session history, and `.md` report downloads.
  * **CLI Pipeline (`pipeline.py`):** Lightweight terminal runner (`run_research_pipeline`) that prints intermediate agent outputs at each stage.

---

## 📂 Project Structure

```text
├── demonstration/       # Project UI & workflow screenshots
│   ├── 1.png
│   └── 2.png
├── app.py               # Streamlit web application & interactive UI
├── pipeline.py          # CLI orchestrator for running the 4-stage pipeline in terminal
├── agents.py            # Gemini ReAct agents (Search, Reader) & Groq LCEL chains (Writer, Critic)
├── tools.py             # Custom @tool definitions (Tavily web_search & BeautifulSoup scrape_url)
├── requirements.txt     # Python dependencies
└── .env                 # Environment variables & API keys (keep excluded via .gitignore)
```

---

## 🛠️ Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/autonomous-multi-agent-research-assistant.git
cd autonomous-multi-agent-research-assistant
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys in `.env`
Create a `.env` file in the root directory of the project and paste your API keys:

```env
GEMINI_API_KEY="Paste Your Key Here"
GROQ_API_KEY="Paste Your Key Here"
TAVILY_API_KEY="Paste Your Key Here"

# Optional keys for future tool extensions
HF_TOKEN="Paste Your Key Here"
OPENWEATHER_API_KEY="Paste Your Key Here"
```

#### Where to Get the Required Free-Tier Keys:
1. **`GEMINI_API_KEY`:** Generate from [Google AI Studio](https://aistudio.google.com/).
2. **`GROQ_API_KEY`:** Generate from [Groq Console](https://console.groq.com/).
3. **`TAVILY_API_KEY`:** Generate from [Tavily AI](https://tavily.com/).

---

## ▶️ How to Run

### Option 1: Launch the Streamlit Web UI (Recommended)
Run the interactive dashboard in your browser:
```bash
streamlit run app.py
```
1. Check the **API Keys** section in the left sidebar to confirm `GEMINI_API_KEY`, `GROQ_API_KEY`, and `TAVILY_API_KEY` show **Connected**.
2. Enter any research topic (or click one of the **Quick-Start Prompts** in the sidebar) and click **🚀 Research**.
3. Watch all 4 agents execute in real time, inspect outputs across the 4 tabs, check your **Critic Score**, and click **⬇️ Download Report (.md)** to export the complete research bundle.

### Option 2: Run via Command Line (`pipeline.py`)
Execute the research pipeline directly in your terminal:
```bash
python pipeline.py
```
When prompted (`Enter a research Topic:`), type your query and press **Enter** to view each agent's step-by-step output in the console.

---

## 👨‍💻 Author

**Shreyash More**
