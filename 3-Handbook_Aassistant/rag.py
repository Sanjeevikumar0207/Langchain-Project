import os
from dotenv import load_dotenv
from typing import List

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_community.vectorstores import FAISS
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.prompts import MessagesPlaceholder


# Load environment variables
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


class Rag_pipeline:
    def __init__(self, model="gemma2-9b-it", embedding="all-MiniLM-L6-v2"):
        self.model = model
        self.embedding = embedding

    def dataparsing_chunking(self, filepath: str) -> List:
        """Load and split PDF into chunks."""
        loader = PyMuPDFLoader(filepath)
        document = loader.load()
        chunker = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = chunker.split_documents(document)
        print(f"✅ Total Chunks Created: {len(chunks)}")
        return chunks

    def embeddings_vectorstores(self, chunks: List):
        """Convert chunks into embeddings and save FAISS vectorstore."""
        embeddings = HuggingFaceEmbeddings(model=self.embedding)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local("faiss_index")
        print("✅ Vectorstore saved to 'faiss_index'")
        return vectorstore

    def rag_chain(self, chunks=None):
        embeddings = HuggingFaceEmbeddings(model=self.embedding)
        loaded_datastore = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )

        dense_retriever = loaded_datastore.as_retriever(
            search_type="similarity", search_kwargs={"k": 6}
        )

        # ✅ Only build BM25 if chunks are provided
        if chunks and len(chunks) > 0:
            sparse_retriever = BM25Retriever.from_documents(chunks)
            sparse_retriever.k = 3
            Hybridretriever = EnsembleRetriever(
                retrievers=[dense_retriever, sparse_retriever],
                weights=[0.7, 0.3]
            )
        else:
            # ✅ fallback: use only dense retriever if no chunks
            Hybridretriever = dense_retriever

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        llm = ChatGroq(model=self.model)
        History_aware_retriever = create_history_aware_retriever(
            llm, Hybridretriever, contextualize_q_prompt
        )

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        document_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(History_aware_retriever, document_chain)
        return rag_chain

if __name__ == "__main__":
    rag = Rag_pipeline()

    # Step 1: parse and chunk
    chunks = rag.dataparsing_chunking(r"E:\Langchain_Project\1-q-a_bot\AcmeTech_Employee_Handbook.pdf")


    # Step 2: save vectorstore locally
    rag.embeddings_vectorstores(chunks)

    print("✅ Vectorstore built and saved locally at 'faiss_index'")

