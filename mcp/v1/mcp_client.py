import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
import os
from dotenv import load_dotenv

load_dotenv()

os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')

server_parameters = StdioServerParameters(
    command='python',
    args=['/Users/utkarsh/Desktop/folder/langchain-tutorials/mcp/v1/math_server.py']
)


client = MultiServerMCPClient(
    {
        "math": {
            "command": "python",
            "args": ['/Users/utkarsh/Desktop/folder/langchain-tutorials/mcp/v1/math_server.py'],
            "transport": "stdio"
        },
        "weather": {
            "url": "http://localhost:8000/mcp",
            "transport": "streamable_http"
        }
    }
)

async def main():
    # async with stdio_client(server_parameters) as (read, write):
    #     async with ClientSession(read, write) as session:
    #         await session.initialize()

    #         tools = await load_mcp_tools(session)
    #         for tool in tools:
    #             print(f"Tool: {tool}")
    #             print(f"Name: {tool.name}")
    #             print(f"Description: {tool.description}")
    #             print(f"Args schema: {tool.args}")
    #             print("-" * 40)

    #         agent = create_react_agent("openai:gpt-4.1", tools)
    #         agent_response = await agent.ainvoke({"messages": "What is (3+4)* 12?"})
    #         print("Agent response is: ", agent_response['messages'][-1].content)

    all_tools = []

    async with client.session("math") as math_session:
        async with client.session("weather") as weather_session:
            math_tools = await load_mcp_tools(math_session)
            all_tools.extend(math_tools)

            weather_tools = await load_mcp_tools(weather_session)
            all_tools.extend(weather_tools)

            agent = create_react_agent("openai:gpt-4.1", all_tools)

            query = "what’s the weather in Delhi?"
            response = await agent.ainvoke({"messages": query})

            print(f"Response is: {response['messages'][-1].content}")



if __name__ == "__main__":
    asyncio.run(main())