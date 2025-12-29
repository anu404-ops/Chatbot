from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms.ollama import Ollama

import streamlit as st
import os
from dotenv import load_dotenv

# ---------------- LOAD ENV ----------------
load_dotenv()

langchain_api_key = os.getenv("LANGCHAIN_API_KEY")
if langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
else:
    st.error("LANGCHAIN_API_KEY not found")
    st.stop()

os.environ["LANGCHAIN_TRACING_V2"] = "true"

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
.chat-user {
    background-color: #DCF8C6;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 8px;
}
.chat-ai {
    background-color: #F1F0F0;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "Select Model",
    ["llama3.1", "llama3", "mistral"]
)

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat_history = []

st.sidebar.markdown("---")
st.sidebar.markdown("💡 **Local LLM using Ollama**")

# ---------------- MAIN TITLE ----------------
st.title("🤖 LangChain AI Chatbot")
st.caption("Local LLaMA + Streamlit + LangChain")

# ---------------- SESSION STATE ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- PROMPT ----------------
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        ("user", "Question: {question}")
    ]
)

# ---------------- LLM ----------------
llm = Ollama(model=model_name)
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# ---------------- INPUT FORM ----------------
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input(
        "Ask your question",
        placeholder="Type your question here..."
    )
    submit = st.form_submit_button("Send")

# ---------------- CHAT LOGIC ----------------
if submit and user_input:
    st.session_state.chat_history.append(("user", user_input))

    with st.spinner("Thinking... 🤔"):
        response = chain.invoke({"question": user_input})

    st.session_state.chat_history.append(("ai", response))

# ---------------- DISPLAY CHAT ----------------
for role, message in st.session_state.chat_history:
    if role == "user":
        st.markdown(
            f"<div class='chat-user'><b>You:</b><br>{message}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='chat-ai'><b>AI:</b><br>{message}</div>",
            unsafe_allow_html=True
        )
