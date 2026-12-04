# 1.加载环境变量
import asyncio
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# uvx 可能不在 PATH 上；用当前 Python 同级的 Scripts 目录定位 uvx.exe，避免 WinError 2
_scripts_dir = os.path.join(os.path.dirname(sys.executable), "Scripts")
_uvx_exe = os.path.join(_scripts_dir, "uvx.exe")
uvx_cmd = _uvx_exe if os.path.exists(_uvx_exe) else "uvx"

# 2.初始化模型
model = init_chat_model(
    model="deepseek-v4-flash",
    extra_body={"thinking": {"type": "disabled"}}
)


async def main():
    # 3.定义工具，用MCP获取工具
    # 3.1.定义mcp client
    client = MultiServerMCPClient(
        {
            "time": {
                "transport": "stdio",
                "command": uvx_cmd,
                "args": [
                    "mcp-server-time",
                    "--local-timezone=Asia/Shanghai"
                ]
            }
        }
    )

    # 3.2.用client拉取tool
    # 注意MultiServerMCPClient是异步的，结果都是协程对象，需要await
    tools = await client.get_tools()

    # 4.创建Agent，绑定模型和工具
    agent = create_agent(
        model=model,
        tools=tools
    )

    # 5.由于MCP的Tool是异步的，所以必须用ainvoke调用Agent，是异步调用
    response = await agent.ainvoke(
        {"messages": [HumanMessage("现在是什么时间")]}
    )
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
