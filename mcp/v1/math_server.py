from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Tool to add 2 numbers"""
    return a + b


@mcp.tool(description='Multiply 2 numbers')
def multiply(a: int, b: int):
    return a * b

if __name__ == "__main__":
    mcp.run(transport="stdio")

