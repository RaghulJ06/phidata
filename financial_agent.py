from phi.agent import Agent
from phi.model.openai.like import OpenAILike
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo

import openai
import os
from dotenv import load_dotenv
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# web search agent
web_search_agent = Agent(
    name="Web Search Agent",
    role="Search the web for the latest information",
    model=OpenAILike(id="gpt-4o-mini"),
    tools=[DuckDuckGo()],
    instructions=["Always include sources"],
    show_tool_calls=True,
    markdown=True
)

# financial agent
finance_agent = Agent(
    name="Financial Agent",
    model=OpenAILike(id="gpt-4o-mini"),
    tools=[
        YFinanceTools(
            stock_price=True,
            analyst_recommendations=True,
            stock_fundamentals=True,
            company_news=True
        ),
        DuckDuckGo()
    ],
    instructions=[
        "Use the YFinance tool to get stock data",
        "Use the DuckDuckGo Search tool to find recent news and information",
        "Use tables to display the data"
    ],
    show_tool_calls=True,
    markdown=True
)

# multi-agent system
multi_ai_agent = Agent(
    team=[web_search_agent, finance_agent],
    instructions=["Always include sources", "Use tables to display the data"],
    show_tool_calls=True,
    markdown=True
)

# query
multi_ai_agent.print_response(
    "Summarize analyst recommendations and share the latest news for NVDA",
    stream=True
)


