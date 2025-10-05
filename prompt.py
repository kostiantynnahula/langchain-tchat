from langchain.vectorstores.chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings()

db = Chroma(
    persist_directory="./emb",
    embedding_function=embeddings,
)

retriever = db.as_retriever()

chat = ChatOpenAI()

chain = RetrievalQA.from_chain_type(
    llm=chat,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True
)

result = chain({
    "query": "What is an interesting fact about the English language?"
})

print(result["result"])