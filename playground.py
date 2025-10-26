import openai
from phidata.agent import Agent
import phi.api
from phi.model.openai import OpenAIChat
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo
from dotenv import load_dotenv

import os
import phi
from phi.playground import PLayground, serve_playground_app

load_dotenv()

phi.api=os.getenv("PHI_API_KEY")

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

app = Playground(agents=[web_search_agent, finance_agent]).get_app()

if __name__ == "__main__":
    serve_playground_app("playground:app",reload=True)