import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()


os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')
GITHUB_TOKEN = os.getenv('GITHUB_ACCESS_TOKEN')

if not GITHUB_TOKEN:
    raise ValueError("GITHUB_PERSONAL_ACCESS_TOKEN not found in .env file. Please add it.")
if not os.getenv('OPENAI_API_KEY'):
    raise ValueError("OPENAI_API_KEY not found in .env file. Please add it.")



client = MultiServerMCPClient(
    {
        "github": {
            "transport": "stdio",
            "command": "docker",
            "args": [
                "run",
                "-i",
                "--rm",
                "-e",
                "GITHUB_PERSONAL_ACCESS_TOKEN",
                "ghcr.io/github/github-mcp-server"
            ],
            "env": {
                "GITHUB_PERSONAL_ACCESS_TOKEN": GITHUB_TOKEN
            }
        }
    }
)

async def main():
    print("Connecting to GitHub MCP server via Docker...")
    
    async with client.session("github") as github_session:
        print("Session started. Loading tools...")
        
        github_tools = await load_mcp_tools(github_session)
        
        print(f"Successfully loaded {len(github_tools)} tools.")
        
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
        
        agent = create_react_agent(llm, github_tools)

        query = "Owner username is Utkjaiswal, branch is main, repository name is mcp-test. What is the code written in main.py, give that as summarized text in response. Let me know what all tools you used.'"
        print(f"\nInvoking agent with query: '{query}'")
        
        inputs = {"messages": [("user", query)]}
        
        response = await agent.ainvoke(inputs)

        final_answer = response['messages'][-1].content
        print("\n--- Agent's Final Response ---")
        print(final_answer)
        print("----------------------------")


if __name__ == "__main__":
    asyncio.run(main())
