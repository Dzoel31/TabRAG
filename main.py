import streamlit as st
from src.utils.settings_store import initialize_session_state

st.set_page_config(
    page_title="TabRAG - Tanya Bareng RAG",
    page_icon=":question:",
)
initialize_session_state(st.session_state)

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None
if "llm_model" not in st.session_state:
    st.session_state.llm_model = None
if "temperature" not in st.session_state:
    st.session_state.temperature = 0.0
if "prefix" not in st.session_state:
    st.session_state.prefix = None


def main():
    st.title("TabRAG - Tanya Bareng RAG")
    st.markdown(
        """
        This is a simple TabRAG - Tanya Bareng RAG application built with Streamlit
        and LangChain. Connect its chat to any OpenAI-compatible model endpoint.
        You can upload PDF documents, chat with the knowledge base, and view the 
        knowledge dashboard.
        - **Knowledge Dashboard**: View and manage your knowledge base.
        - **Chat**: Ask questions about the knowledge base and get answers.

        - Next plans:
            - Add more models.
            - Improve the UI/UX of the application.
        """
    )


# Example navigation using st.navigation and st.Page
pg = st.navigation(
    [
        st.Page(main, title="Home", icon="🏠"),
        st.Page(
            "./src/pages/knowledge_dashboard.py", title="Knowledge Dashboard", icon="📚"
        ),
        st.Page("./src/pages/chat.py", title="Chat", icon="💬"),
        st.Page("./src/pages/settings.py", title="Settings", icon="⚙️"),
    ],
    position="top",
)
pg.run()
