from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Weather")

@mcp.tool(description='Tool to provide weather details for a location')
async def weather(location: str) -> str:
    return f"Its raining in {location}"


if __name__ == "__main__":
    mcp.run(transport='streamable-http')
