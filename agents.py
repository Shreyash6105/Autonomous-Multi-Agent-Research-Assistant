import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url

load_dotenv()

# Free-tier Gemini LLM for Search & Reader agents
gemini_agent_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY"),
    max_retries=2,
)

# Free-tier Groq LLM for Writer & Critic chains
groq_writer_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    reasoning_format="parsed",
    reasoning_effort="low",
    max_retries=2,
)

# 1st agent: searches live web and preserves URLs for scraping
def build_search_agent():
    return create_agent(
        model=gemini_agent_llm,
        tools=[web_search],
        system_prompt=(
            "You are a research search specialist. Always call the web_search tool "
            "to gather live sources. In your final response, list every relevant result "
            "with its exact Title, full URL, and key snippet so downstream agents can scrape them."
        ),
    )

# 2nd agent: scrapes top URLs from search results
def build_reader_agent():
    return create_agent(
        model=gemini_agent_llm,
        tools=[scrape_url],
        system_prompt=(
            "You are a web content extractor. Pick the top 1 to 2 most relevant URLs "
            "from the provided search results and ALWAYS call the scrape_url tool on them. "
            "Summarize the extracted page details while preserving the source URLs."
        ),
    )

# Writer chain
writer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert research writer. Write clear, structured and insightful reports.",
        ),
        (
            "human",
            """
            Write a detailed research report on the topic below.

            Topic: {topic}

            Research Gathered:
            {research}

            Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

            Be detailed, factual and professional.
            """,
        ),
    ]
)

writer_chain = writer_prompt | groq_writer_llm | StrOutputParser()

# Critic chain
critic_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a sharp and constructive research critic. Be honest and specific.",
        ),
        (
            "human",
            """
            Review the research report and evaluate it strictly.

            Report:
            {report}

            Respond in this exact format:

            Score: X/10

            Strengths:
- ...
- ...

            Areas to Improve:
- ...
- ...

            One line verdict:
            "..."
            """,
        ),
    ]
)

critic_chain = critic_prompt | groq_writer_llm | StrOutputParser()