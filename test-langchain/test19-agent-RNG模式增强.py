from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore 
from langchain.agents import create_agent
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter
load_dotenv()
# 第一种-------------------------------采用中间件来实现但是这个缺点很明确简单的问题也会走这个
# # 0.定义动态提示词中间件
# @dynamic_prompt
# def rag_prompt(request: ModelRequest):
#     # 1.拿到用户问题，也就是消息列表中的最后一条消息
#     print("================User Message================")
#     user_input = request.state['messages'][-1].text
#     print(user_input, "\n")

#     # 2.检索知识片段, list[Document], 拼接为字符串
#     docs = vector_store.similarity_search(user_input, k=2)
#     context = "\n\n".join(doc.page_content for doc in docs)
#     print('=============== Context ====================')
#     print(context, "\n")

#     # 3.拼接新系统提示词
#     return f'''
#     你是一个教资考试专家，你根据上下文回答用户问题，不能自己编造答案。答案要简短，直接引用原文。
#     Context: {context}
#     '''
# # 1.初始化模型
# model = init_chat_model(
#     "deepseek-v4-flash",
#     extra_body={'thinking': {'type': 'disabled'}}
# )

# # 1.5 构建向量数据库（RAG 检索）
# # 读取知识文档
# with open('database/评估.md', 'r', encoding='utf-8') as f:
#     doc_text = f.read()

# # 按标题切分文档，得到 list[Document]
# markdown_splitter = MarkdownHeaderTextSplitter(
#     [("#", "h1"), ("##", "h2"), ("###", "h3")],
#     strip_headers=False,
# )
# docs = markdown_splitter.split_text(doc_text)

# # 初始化向量模型与向量数据库
# ollama_embeddings = OllamaEmbeddings(
#     model="qwen3-embedding:0.6b",
#     dimensions=1024,
# )
# vector_store = InMemoryVectorStore(embedding=ollama_embeddings)
# vector_store.add_documents(docs)

# # 2.定义Agent
# agent = create_agent(
#     model,
#     middleware=[rag_prompt],
# )
# from langchain.messages import HumanMessage
# # 测试
# response = agent.invoke({"messages":[HumanMessage("论语中教育的目的是什么？")]})
# print("==============AI Message================")
# print(response["messages"][-1].text)




# 第二种-----------------------采用工具实现，模型自己思考要不要调用增强
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
# ================Agentic RAG===================

# 1.加载环境变量
from dotenv import load_dotenv
load_dotenv()

# 2.初始化模型
model = init_chat_model(
    "deepseek-flash",
    extra_body = {"thinking": {"type": "disabled"}}
)

# 3.定义工具
@tool
def retrieve_docs(query: str):
    """检索知识库，获取与用户提问相关的知识片段"""

    # 1.根据问题检索知识片段
    documents = vector_store.similarity_search(query)

    # 2.拼接知识片段
    context = "\n".join([doc.page_content for doc in documents])

    return context
# 1.5 构建向量数据库（RAG 检索）
# 读取知识文档
with open('database/评估.md', 'r', encoding='utf-8') as f:
    doc_text = f.read()

# 按标题切分文档，得到 list[Document]
markdown_splitter = MarkdownHeaderTextSplitter(
    [("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)
docs = markdown_splitter.split_text(doc_text)

# 初始化向量模型与向量数据库
ollama_embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",
    dimensions=1024,
)
vector_store = InMemoryVectorStore(embedding=ollama_embeddings)
vector_store.add_documents(docs)
# 4.定义Agent，绑定model和Tool
agent = create_agent(
    model,
    tools=[retrieve_docs],
    system_prompt="你是一个教资考试专家，回答与教资相关问题时，必须调用工具检索文档，根据文档回答用户的问题，不能自己编造答案。答案要简短，直接引用原文。"
)
# 测试
# from langchain_core.messages import HumanMessage

# response = agent.invoke(
#     {"messages": [HumanMessage("论语中教育的目的是什么？")]} # 查询重写
# )
# for message in response['messages']:
#     message.pretty_print()
# 测试
from langchain_core.messages import HumanMessage

response = agent.invoke(
    {"messages": [HumanMessage("你好")]} # 查询重写
)
for message in response['messages']:
    message.pretty_print()