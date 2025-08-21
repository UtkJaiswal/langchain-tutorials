import asyncio
import os
import json
import re
from datetime import datetime
from typing import TypedDict, List, Dict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools


load_dotenv()

GITHUB_TOKEN = os.getenv('GITHUB_ACCESS_TOKEN')
if not GITHUB_TOKEN:
    raise ValueError("GITHUB_ACCESS_TOKEN not found in .env file.")
if not os.getenv('OPENAI_API_KEY'):
    raise ValueError("OPENAI_API_KEY not found in .env file.")


class AgentState(TypedDict):
    repo_owner: str
    repo_name: str
    branch_name: str
    issue_number: int
    issue_description: str
    files_to_examine: List[str]
    file_contents: Dict[str, str]
    analysis_and_plan: str
    code_changes: Dict[str, str]
    new_branch_name: str
    pull_request_url: str
    steps: List[str]


async def run_autonomous_agent(prompt: str):
    mcp_client = MultiServerMCPClient({
        "github": {
            "transport": "stdio", "command": "docker",
            "args": ["run", "-i", "--rm", "-e", "GITHUB_PERSONAL_ACCESS_TOKEN", "ghcr.io/github/github-mcp-server"],
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": GITHUB_TOKEN}
        }
    })
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    async with mcp_client.session("github") as github_session:
        print("Session opened. Loading tools...")
        all_tools = await load_mcp_tools(github_session)
        tools_map = {tool.name: tool for tool in all_tools}
        print(f"Successfully loaded {len(tools_map)} tools.")

        print("\n--- Stage 1: Deploying Scout Agent to find an open issue... ---")
        try:
            scout_agent_tools = [tools_map["list_issues"]]
            scout_agent = create_react_agent(llm, scout_agent_tools)
            
            parts = prompt.split()
            repo_str, branch = parts[4], parts[5]
            owner, repo_name = repo_str.split('/')
            
            scout_query = f"List open issues in the repository {owner}/{repo_name}."
            scout_response = await scout_agent.ainvoke({"messages": [("user", scout_query)]})
            scout_result_text = scout_response['messages'][-1].content
            print(f"   Scout Agent found: {scout_result_text}")

            issue_num_match = re.search(r"Issue #(\d+)", scout_result_text)
            if not issue_num_match:
                raise ValueError("Scout Agent failed to find an issue number.")
            
            issue_number = int(issue_num_match.group(1))
            issue_description = scout_result_text

        except Exception as e:
            print(f"   Scout Agent failed to discover an issue. Aborting. Error: {e}")
            return
        
        print("\n--- Stage 2: Deploying Worker Agent with discovered issue... ---")

        async def invoke_tool(tool_name: str, **kwargs) -> any:
            print(f"   - Executing tool '{tool_name}' with args: {kwargs}")
            target_tool = tools_map[tool_name]
            return await target_tool._arun(**kwargs, config=None)

        
        async def plan_file_retrieval(state: AgentState) -> Dict:
            print("--- Worker Step 1: Intuiting Relevant Files from Issue Description ---")
            issue_desc = state["issue_description"]
            
            prompt = f"""
            Based *only* on the following issue description, what is the most likely file path that needs to be fixed?

            Issue:
            {issue_desc}

            Respond ONLY with a valid JSON object containing a single key "files" with a list containing the single most likely file path.
            For example: {{"files": ["src/api/main.py"]}}
            """
            response = await llm.ainvoke(prompt)
            
            print(f"   Raw LLM Response for file plan: '{response.content}'")
            try:
                cleaned_response = response.content.strip().replace("```json", "").replace("```", "")
                data = json.loads(cleaned_response)
                files = data["files"]
                if not files:
                    raise ValueError("LLM returned an empty list of files.")
                print(f"   LLM intuited the relevant file(s): {files}")
                return {"files_to_examine": files, "steps": state.get("steps", []) + [f"Intuited to examine files: {files}."]}
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                error_message = f"Failed to parse a valid file plan from the LLM. Error: {e}"
                print(f"   {error_message}")
                raise ValueError(error_message)

        async def retrieve_file_contents(state: AgentState) -> Dict:
            print("--- Worker Step 2: Retrieving File Contents ---")
            owner, repo, branch, files = state["repo_owner"], state["repo_name"], state["branch_name"], state["files_to_examine"]
            contents = {}
            for file_path in files:
                try:
                    file_data = await invoke_tool("get_file_contents", owner=owner, repo=repo, path=file_path, ref=f"heads/{branch}")
                    if isinstance(file_data, tuple): contents[file_path] = file_data[1][0].resource.text
                    else: contents[file_path] = file_data.get('content')
                    print(f"   - Successfully fetched '{file_path}'.")
                except Exception as e:
                    contents[file_path] = f"Error fetching file: {e}"
            return {"file_contents": contents, "steps": state.get("steps", []) + ["Retrieved content of relevant files."]}
        
        async def analyze_code_and_generate_fix(state: AgentState) -> Dict:
            print("--- Worker Step 3: Analyzing Code and Generating Fix ---")
            prompt = f'You are an expert software engineer. Fix the issue described below, given the relevant file contents.\n\nIssue:\n{state["issue_description"]}\n\nFiles:\n{json.dumps(state["file_contents"], indent=2)}\n\nRespond with a JSON object with two keys: "analysis" (your plan) and "code_changes" (a dict of filepath: new_full_content).'
            response = await llm.ainvoke(prompt)
            data = json.loads(response.content.strip().replace("```json", "").replace("```", ""))
            print(f"   LLM Analysis: {data['analysis']}")
            return {"analysis_and_plan": data['analysis'], "code_changes": data['code_changes'], "steps": state.get("steps", []) + ["Analyzed code and generated fix."]}

        async def implement_fix(state: AgentState) -> Dict:
            print("--- Worker Step 4: Implementing Fix in a New Branch ---")
            owner, repo, branch, issue_num = state["repo_owner"], state["repo_name"], state["branch_name"], state["issue_number"]
            branch_name = f"fix/issue-{issue_num}-{int(datetime.now().timestamp())}"
            await invoke_tool("create_branch", owner=owner, repo=repo, branch=branch_name, from_branch=branch)
            files_to_push = [{"path": path, "content": content} for path, content in state["code_changes"].items()]
            await invoke_tool("push_files", owner=owner, repo=repo, branch=branch_name, message=f"Fix: Resolve issue #{issue_num}", files=files_to_push)
            return {"new_branch_name": branch_name, "steps": state.get("steps", []) + [f"Committed fix to branch {branch_name}."]}

        async def create_pull_request(state: AgentState) -> Dict:
            print("--- Worker Step 5: Creating Pull Request ---")
            owner, repo, branch, issue_num = state["repo_owner"], state["repo_name"], state["branch_name"], state["issue_number"]
            title = f"Fix for Issue #{issue_num}"
            body = f"This PR was automatically generated by an AI agent to resolve issue #{issue_num}.\n\n**Agent's Plan:**\n{state['analysis_and_plan']}"
            pr_tuple = await invoke_tool("create_pull_request", owner=owner, repo=repo, title=title, head=state["new_branch_name"], base=branch, body=body)
            pr_url = f"https://github.com/{owner}/{repo}/pulls"
            print(f"   SUCCESS! Pull Request created. Please find it here: {pr_url}")
            return {"pull_request_url": pr_url, "steps": state.get("steps", []) + [f"Created Pull Request at {pr_url}"]}

        workflow = StateGraph(AgentState)
        workflow.add_node("plan_file_retrieval", plan_file_retrieval)
        workflow.add_node("retrieve_file_contents", retrieve_file_contents)
        workflow.add_node("analyze_code_and_generate_fix", analyze_code_and_generate_fix)
        workflow.add_node("implement_fix", implement_fix)
        workflow.add_node("create_pull_request", create_pull_request)

        workflow.set_entry_point("plan_file_retrieval")
        workflow.add_edge("plan_file_retrieval", "retrieve_file_contents")
        workflow.add_edge("retrieve_file_contents", "analyze_code_and_generate_fix")
        workflow.add_edge("analyze_code_and_generate_fix", "implement_fix")
        workflow.add_edge("implement_fix", "create_pull_request")
        workflow.add_edge("create_pull_request", END)
        worker_app = workflow.compile()
        
        initial_input = {
            "repo_owner": owner, "repo_name": repo_name, "branch_name": branch, 
            "issue_number": issue_number, "issue_description": issue_description,
            "steps": [f"Scout Agent discovered issue #{issue_number}."]
        }
        
        final_state = None
        async for event in worker_app.astream(initial_input):
            if "__end__" not in event:
                node_name = list(event.keys())[0]
                print(f"\nFinished step: {node_name}")
                print("="*20)
                final_state = event[node_name]

        print("\nAgent finished process.")
        if final_state and final_state.get("pull_request_url"):
            print(f"\nFinal Result: {final_state['pull_request_url']}")
        else:
            print("\nAgent finished without creating a pull request.")
        
        print("\nSummary of steps taken:")
        if final_state and final_state.get('steps'):
            for step in final_state.get('steps', []):
                print(f"- {step}")

if __name__ == "__main__":
    user_prompt = "Fix the issue in Utkjaiswal/mcp-test main"
    asyncio.run(run_autonomous_agent(user_prompt))