from langgraph.runtime import Runtime
from langchain.agents import AgentState
from langchain.agents.middleware import after_model
from dotenv import load_dotenv
load_dotenv()
# 2.导入所需模块
import base64
from typing import Callable
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
# 加载环境变量
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
load_dotenv()
from langchain_tavily import TavilySearch
# 第一种方法-------------------自定义函数
# # 1.定义自定义state，记录模型调用次数
# class CustomState(AgentState):
#     """扩展Agent状态，添加自定义字段"""
#     model_call_count: int  # 模型调用次数


# # 2.定义中间件
# @after_model(state_schema=CustomState)
# def increment_counter(
#     state: CustomState,
#     runtime: Runtime
# ):

#     # 读取State中的count值
#     current_count = state.get("model_call_count", 0)
#     # 返回dict，其中的key/value是要更新的State值
#     return {"model_call_count": current_count + 1}
# # 创建智能体，设置middleware
# agent = create_agent(
#     model="deepseek-chat",
#     middleware=[increment_counter],
#     checkpointer=InMemorySaver()
# )
# config = {"configurable": {"thread_id": "1"}}

# # 调用智能体
# response = agent.invoke(
#     {"messages": [HumanMessage("Hello")],},
#     config
# )

# print(response)


# 第二种方法-----------------类自定义

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import (
    ModelCallResult,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langgraph.types import Command


class LoggingMiddleware(AgentMiddleware):

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        try:
            print(f"\n=======About to call model with {len(request.messages)} messages=======")
            return handler(request)
        except Exception as e:
            print(f"\n=======[错误]: {str(e)}=======")
            return AIMessage("调用模型失败，请重试~")

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        print(f"\n=======调用工具: {request.tool_call['name']}=======")
        print(f"\n=======参数: {request.tool_call['args']}=======")
        try:
            result = handler(request)
            print("\n=======工具调用成功！=======")
            return result
        except Exception as e:
            print(f"\n=======工具调用失败: {e}=======")
            raise


@tool
def get_weather(location: str):
    """查询指定城市的天气信息"""
    return f"Current weather in {location} is sunny, 25℃."


agent = create_agent(
    model="deepseek-chat",
    middleware=[LoggingMiddleware()],
    tools=[get_weather],
)

for chunk, metadata in agent.stream(
    {"messages": [HumanMessage("杭州今天天气如何？")]},
    stream_mode="messages"
):
    if chunk and chunk.content:
        print(chunk.content, end="", flush=True)