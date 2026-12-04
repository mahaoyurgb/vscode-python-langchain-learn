import asyncio

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

load_dotenv()


async def main():
    # 连接Kiwi MCP服务器
    # 注意：langchain-mcp-adapters 0.1.0 起不再支持 async with，直接实例化并 await get_tools()
    client = MultiServerMCPClient(
        {
            "kiwi-com-flight-search": {
                "transport": "http",
                "url": "https://mcp.kiwi.com"
            }
        }
    )
    # 注意MultiServerMCPClient是异步的，结果都是协程对象，需要await
    tools = await client.get_tools()

    agent = create_agent(
        model="deepseek-chat",
        tools=tools,
        system_prompt="You are a travel agent. Help user find best flights. No follow up questions. If the user uses Chinese, use zh-cn as the locale value."
    )

    response = await agent.ainvoke({
        "messages": [HumanMessage("查一下2026年11月20日晚上从北京飞杭州的航班。")]
    })

    for message in response["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    asyncio.run(main())
