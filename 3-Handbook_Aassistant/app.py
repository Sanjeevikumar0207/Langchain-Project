import os
import streamlit as st
from dotenv import load_dotenv
from rag import Rag_pipeline  


load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

@st.cache_resource
def setup_rag():
    rag = Rag_pipeline()
    rag_chain = rag.rag_chain() 

rag_chain = setup_rag()

st.set_page_config(page_title="AcmeTech Q&A Bot", layout="wide")

# Sidebar with info
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=100)
    st.markdown("## 🤖 AcmeTech Q&A Bot")
    st.write(
        """
        Welcome to the **Employee Handbook Assistant**.  
        Ask me anything about company policies, leave rules, benefits, or procedures.  
        I'll search the handbook and give you concise answers.
        """
    )
    st.markdown("---")
    st.caption("⚡ Powered by LangChain, FAISS, HuggingFace, and Groq")


st.markdown(
    """
    <div style="text-align: center; padding: 10px; background-color: #f5f7fa; border-radius: 10px; margin-bottom: 20px;">
        <h1 style="color:#2E86C1;">🤖 AcmeTech Employee Handbook Q&A</h1>
        <p style="color: #566573;">Your personal assistant for quick answers about company policies</p>
    </div>
    """,
    unsafe_allow_html=True,
)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


query = st.chat_input("💬 Ask a question about the handbook...")

if query:
    st.session_state.chat_history.append({"role": "user", "content": query})

    with st.spinner("🔎 Searching the handbook for answers..."):
        response = rag_chain.invoke(
            {"input": query, "chat_history": st.session_state.chat_history}
        )
    st.session_state.chat_history.append(
        {"role": "assistant", "content": response["answer"]}
    )

# Render chat messages with bubbles
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.chat_message("user").markdown(f"👤 **You:** {msg['content']}")
    else:
        st.chat_message("assistant").markdown(f"🤖 **Bot:** {msg['content']}")
