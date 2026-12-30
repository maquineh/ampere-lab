import asyncio, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    async with stdio_client(
        StdioServerParameters(
            command=sys.executable,
            args=["tools/code_mcp.py"],
            env={"PYTHONPATH": __import__("os").getenv("PYTHONPATH", "")},
        )
    ) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            assert {t.name for t in (await session.list_tools()).tools} == {
                "code_search",
                "code_impact",
                "code_ask",
            }
            print("MCP handshake and discovery OK")


if __name__ == "__main__":
    asyncio.run(main())
