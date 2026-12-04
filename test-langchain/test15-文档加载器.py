# from langchain_community.document_loaders import PyPDFLoader
# 第一个----------------------初级文档加载器
# # 初始化并配置文档加载器
# loader = PyPDFLoader(
#     file_path='database/贵州茅台研报.pdf',
#     mode="page" # single: 整个文件作为1页文档. page：按PDF分页
# )

# # 加载PDF文件，得到list[Document]
# docs = loader.load()
# print(f'文档数量:{len(docs)}')

# # 遍历，得到每一个Document，都包含page_content和metadata两个属性
# for i, doc in enumerate(docs):
#     print(f"==============Doc_{i}=================")
#     print("metadata = ", doc.metadata)
#     print("page_content = ", doc.page_content)




# 第二个-------------------------高级文档加载器
from mineru import MinerU
import os
from dotenv import load_dotenv
load_dotenv()

# 1.创建客户端
client = MinerU(token = os.getenv("MINERU_TOKEN"))
# 解析文件
# 获取markdown
# print(result.markdown)
# 解析文件，支持各种自定义参数，例如：ocr、
result = client.extract('database/sample.pdf', ocr=True)
# 获取markdown
print(result.markdown)
# 输出到本地
result.save_all('database/output')
