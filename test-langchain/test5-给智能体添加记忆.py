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


#第一个---------------------------------短期记忆
# from langgraph.checkpoint.memory import InMemorySaver
# agent = create_agent(
#     "deepseek-chat",
#     checkpointer=InMemorySaver()
# )
# config = {"configurable": {"thread_id": "thread_1"}}

# # 第一次调用，告知AI我的信息
# response = agent.invoke(
#     {"messages": [HumanMessage(content="你好，我叫虎哥，我最喜欢猫猫。")]},
#     config # 调用时添加thread_id，区分不同会话
# )

# print(response["messages"][-1].text)
# # 第二次调用，询问我的信息，这次带上thread_id，唤起记忆
# response = agent.invoke(
#     {"messages": [HumanMessage(content="我最喜欢的动物是什么？")]},
#     config # 调用时添加thread_id
# )

# print(response["messages"][-1].text)















#第二个--------------------------------------基于数据库的持久化记忆
# import sqlite3
# from langgraph.checkpoint.sqlite import SqliteSaver

# # 初始化checkpointer
# checkpointer = SqliteSaver(sqlite3.connect("database/checkpoint1.db", check_same_thread=False))
# # 自动建表
# checkpointer.setup()

# # 创建agent
# agent = create_agent(
#     "deepseek-chat",
#     checkpointer=checkpointer,
# )
# config = {"configurable": {"thread_id": "thread_2"}}
# # 第一次调用，告知AI我的信息
# response = agent.invoke(
#     {"messages": [HumanMessage(content="你好，我叫虎哥，我最喜欢猫猫。")]},
#     config # 调用时添加thread_id，区分不同会话
# )

# print(response["messages"][-1].text)
# # 第二次调用，询问我的信息，这次带上thread_id，唤起记忆
# response = agent.invoke(
#     {"messages": [HumanMessage(content="我最喜欢的动物是什么？")]},
#     config # 调用时添加thread_id
# )

# print(response["messages"][-1].text)



#第三个---------------------记忆管理
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig

# 初始化checkpointer
checkpointer = InMemorySaver()
# 初始化中间件
middleware = SummarizationMiddleware(
    model="deepseek-chat",
    trigger=("messages", 3), #  触发时机，当消息数超过3时，进行总结
    keep=("messages", 1) #  保留的会话数，超过2条
)
# 创建agent
agent = create_agent(
    model="deepseek-chat",
    middleware=[middleware],
    checkpointer=checkpointer,
)
config: RunnableConfig = {"configurable": {"thread_id": "1"}}
# 制造长会话历史
agent.invoke({"messages": "你好，我是虎哥."}, config)
agent.invoke({"messages": "我最喜欢的运动是乒乓"}, config)
agent.invoke({"messages": "我最喜欢的动物是猫猫"}, config)
# 测试效果
final_response = agent.invoke({"messages": "你还记得我吗？"}, config)


print(final_response["messages"][-1].content)