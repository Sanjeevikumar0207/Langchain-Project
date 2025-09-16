import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

## Loading the API keys from the env file
load_dotenv()
os.environ["GRQO_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

## Setting up the chat model and embedding model
Model = ChatGroq(model="gemma2-9b-it")
Embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

## App initialization
st.title("Conversational RAG With PDF uploads and chat history")
st.info("Upload PDF(s) and chat with their content")

## Session state for history
session_id = st.text_input("Session Id", value="Defaultid")
if 'store' not in st.session_state:
    st.session_state.store = {}

## Upload file
uploaded_files = st.file_uploader("Choose PDF file(s)", type="pdf", accept_multiple_files=True)

if uploaded_files:
    documents = []
    for uploaded_file in uploaded_files:
        temppdf = f"./temp.pdf"
        with open(temppdf, "wb") as file:
            file.write(uploaded_file.getvalue())

        loader = PyMuPDFLoader(temppdf)
        docs = loader.load()
        documents.extend(docs)

    ## Rag-Pipeline
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
    splits = text_splitter.split_documents(documents)
    vectorstore = Chroma.from_documents(documents=splits, embedding=Embeddings)
    retriever = vectorstore.as_retriever()

    ## History Aware retriever
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question..."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [("system", contextualize_q_system_prompt),
         MessagesPlaceholder("chat_history"),
         ("human", "{input}")]
    )
    history_aware_retriever = create_history_aware_retriever(Model, retriever, contextualize_q_prompt)

    ## System prompt setting:
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following context to answer the question: {context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt),
         MessagesPlaceholder("chat_history"),
         ("human", "{input}")]
    )
    question_answer_chain = create_stuff_documents_chain(Model, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    ## History manager
    def get_session_history(session: str) -> BaseChatMessageHistory:
        if session_id not in st.session_state.store:
            st.session_state.store[session_id] = ChatMessageHistory()
        return st.session_state.store[session_id]

    ## Conversation Rag chain:
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain, get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    ## User Input and Display
    user_input = st.text_input("Your question:")
    if user_input:
        session_history = get_session_history(session_id)
        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}}
        )
        st.write("Assistant:", response['answer'])

else:
    st.warning(" Please upload at least one PDF to start chatting.")
