# 1.加载环境变量
from dotenv import load_dotenv
# 2.导入所需模块
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from typing import Literal
from pydantic import BaseModel, Field
load_dotenv()
# 第一个---------------------------------------自定义工具
# # 第一个工具例如一个查询天气的too
# @tool
# def square_root(x: float) -> float:
#     """计算指定数字的平方根"""
#     return x ** 0.5

# # 第二个工具查询天气
# class WeatherInput(BaseModel):
#     """查询天气的输入参数."""
#     location: str = Field(description="City name or coordinates")
#     units: Literal["celsius", "fahrenheit"] = Field(
#         default="celsius",
#         description="Temperature unit preference"
#     )
#     include_forecast: bool = Field(
#         default=False,
#         description="Include 5-day forecast"
#     )
# @tool(args_schema=WeatherInput)
# def get_weather(location: str, units: str = "celsius", include_forecast: bool = False) -> str:
#     """Get current weather and optional forecast."""
#     temp = 22 if units == "celsius" else 72
#     result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
#     if include_forecast:
#         result += "\nNext 5 days: Sunny"
#     return result


# # 创建智能体，并添加工具
# agent = create_agent(
#     model="deepseek-chat",
#     tools=[square_root, get_weather],
#     system_prompt="你是一个智能助手，你使用工具来解决用户问题。"
# )


# # 调用智能体
# for token, metadata in agent.stream(
#     {"messages": [HumanMessage(content="467的平方根是多少?")]},
#     stream_mode="messages"
# ):
#     print(token.content, end="", flush=True)
    

# for token, metadata in agent.stream(
#     {"messages": [HumanMessage(content="北京和杭州接下来几天天气如何?")]},
#     stream_mode="messages"
# ):
#     print(token.content, end="", flush=True)

# 第二个---------------------------------------预定义工具





from langchain_tavily import TavilySearch

# 初始化工具，并设置参数，具体参数设置参考官网
tool = TavilySearch(
    max_results=5,
    topic="general",
    # include_answer=False,
    # include_raw_content=False,
    # include_images=False,
    # include_image_descriptions=False,
    # search_depth="basic",
    # time_range="day",
    # include_domains=None,
    # exclude_domains=None
)

agent = create_agent(
    model="deepseek-chat",
    tools=[tool],
    system_prompt="你是一个智能助手，你使用工具来解决用户问题。"
)

response = agent.invoke(
    {"messages": [HumanMessage(content="蒸蚌是什么梗？")]},
)

# 获取结构化输出，只取最后一条消息的回答内容
answer = response["messages"][-1].content
if not isinstance(answer, str):  # 新版 LangChain 内容块是列表形式
    answer = "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in answer
    )
print(response["messages"][-1].text)