import os
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper


load_dotenv()

model = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="openai/gpt-oss-120b",
    temperature=0.3,
)

wrapper = DuckDuckGoSearchAPIWrapper(region="in-en", max_results=5)
search_tool = DuckDuckGoSearchRun(api_wrapper=wrapper)

@tool
def get_weather_data(city: str) -> str:
    """Fetch the current weather data for a given city."""
    url = "https://api.weatherstack.com/current"
    params = {
        "access_key": os.getenv("WEATHERSTACK_API_KEY"),
        "query": city,
    }
    response = requests.get(url, params=params, timeout=10)
    return response.text  # return a string so the model can read it

agent = create_agent(
    model=model,
    tools=[search_tool, get_weather_data],
    system_prompt=(
        "You are a helpful assistant. Use the search tool for general facts "
        "and the weather tool for current weather."
    ),
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Find the capital of Madhya Pradesh, then find its current weather condition",
            }
        ]
    }
)

print(result["messages"][-1].content)