# 1.加载环境变量
from dotenv import load_dotenv
load_dotenv()
# 2.导入所需模块
import base64
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent



# # 第一个------------------上传本地图片
# # # 读取图片字节流
# img_bytes = open(r"C:\Users\27167\Pictures\Saved Pictures\t01349e52d2aab08f1a.jpg", "rb").read()
# img_b64 = base64.b64encode(img_bytes).decode("utf-8")



# # 4.初始化模型（用 .env 里的 DEEPSEEK_API_KEY，注意是对象不是字符串）
# model = init_chat_model("deepseek-flash", model_provider="deepseek")

# # 5.定义Agent
# agent = create_agent(
#     model,            # 模型对象
    
# )

# # 6.调用模型
# multimodal_message = HumanMessage(
#     content=[
#         {
#             "type": "image_url",
#             "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
#         },
#         {"type": "text", "text": "给我讲讲图片中的城市"}
#     ]
# )


# # 4.调用Agent，发送多模态消息
# response = agent.invoke(
#     {"messages": [multimodal_message]}
# )

# print(response['messages'][-1].content)


# 第二个---------------上传在线图片
# 1.加载环境变量
from dotenv import load_dotenv
load_dotenv()
# 2.导入所需模块
import base64
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

# 读取图片字节流


# 4.初始化模型（用 .env 里的 DEEPSEEK_API_KEY，注意是对象不是字符串）
model = init_chat_model("deepseek-flash", model_provider="deepseek")

# 5.定义Agent
agent = create_agent(
    model,            # 模型对象
   
)

# 6.调用模型
multimodal_message = HumanMessage(
    content=[
        {"type": "image",
         "url": "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20241022/emyrja/dog_and_girl.jpeg"},
        {"type": "text", "text": "这些图描绘了什么内容？"}
    ])



# 4.调用Agent，发送多模态消息
response = agent.invoke(
    {"messages": [multimodal_message]}
)

print(response['messages'][-1].content)
