from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings

class NaiveRAG:
    def __init__(self, retrieval_model, llm):
        self.retrieval_model = retrieval_model
        self.llm = llm
        self.qa_chain = RetrievalQA(llm=self.llm, retriever=self.retrieval_model)

    def query(self, question):
        return self.qa_chain.run(question)

# Set up the environment
embeddings = OpenAIEmbeddings(model_name="claude-s3.5")
vectordb = Chroma(embedding_function=embeddings)

naive_rag = NaiveRAG(retrieval_model=vectordb, llm=OpenAI(model_name="claude-s3.5"))

# Example query
# response = naive_rag.query("What is LangChain?")
# print(response)
