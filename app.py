import streamlit as st
import tempfile
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load environment variables from .env file
load_dotenv()
api_key = os.getenv('GROQ_API_KEY')

# Enhanced UI Setup
st.set_page_config(
    page_title="AI Agent Pro",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Advanced Multi-Mode AI Agent with RAG, Web Search & General Chat"
    }
)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* Main theme */
    :root {
        --primary-color: #6366f1;
        --secondary-color: #8b5cf6;
        --success-color: #10b981;
        --warning-color: #f59e0b;
        --danger-color: #ef4444;
    }
    
    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom styling */
    .main {
        padding-top: 2rem;
    }
    
    /* Title styling */
    .stTitle {
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem !important;
    }
    
    /* Chat message styling */
    .stChatMessage {
        border-radius: 12px !important;
        padding: 1rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Input styling */
    .stChatInputContainer {
        background: linear-gradient(135deg, #f8f9ff 0%, #f0f4ff 100%);
        border-radius: 15px !important;
        border: 2px solid #e0e7ff !important;
        padding: 1rem !important;
        margin-top: 1.5rem !important;
    }
    
    /* Sidebar styling */
    [data-testid="sidebar"] {
        background: linear-gradient(180deg, #1f2937 0%, #111827 100%);
    }
    
    .sidebar-content {
        padding: 2rem 1rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(99, 102, 241, 0.3);
    }
    
    /* Metric styling */
    .metric-container {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
    }
    
    /* Info box styling */
    .info-box {
        background: #f0f9ff;
        border-left: 4px solid #06b6d4;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Header with gradient
col1, col2 = st.columns([4, 1])
with col1:
    st.markdown("<h1 style='text-align: left; background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3.5rem; font-weight: 800;'>🚀 AI Agent Pro</h1>", unsafe_allow_html=True)
with col2:
    st.markdown("### ✨", unsafe_allow_html=True)

st.markdown("<p style='font-size: 1.1rem; color: #6b7280; margin-top: -1rem;'>Advanced Multi-Mode Intelligence Platform</p>", unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    st.markdown("### ⚙️ Configuration Center", unsafe_allow_html=True)
    st.divider()
    
    # API Key Status - Loaded from .env
    st.markdown("**🔐 Authentication**", unsafe_allow_html=True)
    if api_key:
        api_key_status = "✅ Connected"
        status_color = "#10b981"
    else:
        api_key_status = "❌ Not Connected"
        status_color = "#ef4444"
    st.markdown(f"<p style='color: {status_color}; font-weight: 600;'>{api_key_status}</p>", unsafe_allow_html=True)
    st.info("🔑 API key loaded from `.env` file for security")
    
    # Fallback: Allow manual input if .env key is not working
    with st.expander("⚠️ Manual API Key (If .env fails)", expanded=False):
        manual_api_key = st.text_input(
            "Enter Groq API Key (fallback)",
            type="password",
            placeholder="gsk_...",
            help="Use this only if .env key is not working"
        )
        if manual_api_key:
            api_key = manual_api_key
            st.success("Using manual API key")
    
    st.divider()
    
    # Mode Selection
    st.markdown("**🎯 Select Your Mode**", unsafe_allow_html=True)
    mode_descriptions = {
        "💬 General Chat": "Pure AI-powered conversation",
        "🌐 Web Search": "Real-time web search + AI",
        "📚 RAG Mode": "Query your documents"
    }
    
    selected_mode = st.radio(
        "Choose interaction mode:",
        list(mode_descriptions.keys()),
        key="mode_select"
    )
    st.info(f"**Mode Info:** {mode_descriptions[selected_mode]}")
    
    # Convert display name back to actual mode
    mode = selected_mode.split(" ", 1)[1]
    
    st.divider()
    
    # RAG Mode Specific UI
    uploaded_file = None
    if "RAG" in selected_mode:
        st.markdown("**📄 Enterprise Knowledge Base**", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload PDF document",
            type=["pdf"],
            help="Supported formats: PDF"
        )
        if uploaded_file:
            st.success(f"✅ Loaded: {uploaded_file.name}")
    
    st.divider()
    
    # Stats
    st.markdown("**📊 Session Stats**", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Messages", len([m for m in st.session_state.get("chat_history", []) if isinstance(m, HumanMessage)]))
    with col2:
        st.metric("Mode", mode)
    
    st.divider()
    
    # Chat History Viewer
    st.markdown("**📜 Conversation History**", unsafe_allow_html=True)
    
    # Controls
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.chat_history = [
                AIMessage(content="👋 Hello! I'm your AI Assistant. I'm ready to help you with:\n\n**💬 General Chat** - Ask me anything!\n**🌐 Web Search** - Get real-time information\n**📚 RAG Mode** - Query your uploaded documents\n\nHow can I assist you today?")
            ]
            st.success("Chat cleared!")
            st.rerun()
    
    # Display chat history in expandable section
    with st.expander("📖 View All Messages", expanded=False):
        chat_messages = st.session_state.get("chat_history", [])
        
        if len(chat_messages) <= 1:
            st.info("No messages yet. Start a conversation!")
        else:
            for idx, msg in enumerate(chat_messages[1:], 1):  # Skip initial greeting
                if isinstance(msg, HumanMessage):
                    st.markdown(f"**👤 You ({idx}):**")
                else:
                    st.markdown(f"**🤖 Assistant ({idx}):**")
                
                # Truncate long messages for sidebar display
                content = msg.content
                if len(content) > 200:
                    with st.expander(f"📝 Message {idx} (truncated)", expanded=False):
                        st.write(content)
                else:
                    st.write(content)
                st.divider()

# 2. Short-Term Memory Initialization
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="👋 Hello! I'm your AI Assistant. I'm ready to help you with:\n\n**💬 General Chat** - Ask me anything!\n**🌐 Web Search** - Get real-time information\n**📚 RAG Mode** - Query your uploaded documents\n\nHow can I assist you today?")
    ]

# 3. Vector Database Initialization (Session State)
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

# Process Uploaded File for RAG Mode
if "RAG" in selected_mode and uploaded_file is not None and st.session_state.vector_store is None:
    progress_container = st.container()
    
    with progress_container:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown("**📄 Processing Document...**")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Save file
            status_text.text("📝 Saving file...")
            progress_bar.progress(10)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Step 2: Load PDF
            status_text.text("📖 Loading PDF...")
            progress_bar.progress(25)
            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()
            
            # Step 3: Split documents
            status_text.text(f"✂️ Splitting into chunks ({len(docs)} pages)...")
            progress_bar.progress(40)
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)
            
            # Step 4: Initialize embeddings (cached)
            status_text.text(f"🧠 Initializing embeddings model (this may take 1-2 min on first run)...")
            progress_bar.progress(55)
            if st.session_state.embeddings is None:
                st.session_state.embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
            embeddings = st.session_state.embeddings
            
            # Step 5: Create vector store
            status_text.text(f"🔍 Creating vector database ({len(splits)} chunks)...")
            progress_bar.progress(70)
            st.session_state.vector_store = Chroma.from_documents(documents=splits, embedding=embeddings)
            
            # Cleanup
            os.unlink(tmp_file_path)
            progress_bar.progress(100)
            status_text.empty()
            
            st.success(f"✅ Successfully ingested {len(splits)} document chunks!")
            
        except Exception as e:
            status_text.empty()
            progress_bar.empty()
            st.error(f"❌ Error processing document: {str(e)}")
            st.session_state.vector_store = None

# 4. Display Chat History with Enhanced UI
st.markdown("### 💬 Conversation", unsafe_allow_html=True)
chat_container = st.container()

with chat_container:
    for message in st.session_state.chat_history:
        if isinstance(message, AIMessage):
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(message.content)
        else:
            with st.chat_message("user", avatar="👤"):
                st.markdown(message.content)

# 5. Handle User Input & Routing
user_query = st.chat_input(
    placeholder="✍️ Type your question here...",
    key="user_input"
)

if user_query:
    if not api_key:
        st.error("🔒 Please set your GROQ_API_KEY in the `.env` file to continue.")
        st.stop()

    # Display user message
    st.session_state.chat_history.append(HumanMessage(content=user_query))
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    # Initialize the LLM
    llm = ChatGroq(
        api_key=api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.7
    )

    with st.chat_message("assistant", avatar="🤖"):
        try:
            if mode == "General Chat":
                # Mode 1: Pure LLM Knowledge
                with st.spinner("🤔 Thinking..."):
                    response = llm.invoke(st.session_state.chat_history)
                    final_answer = response.content

            elif mode == "Web Search":
                # Mode 2: Real-time Web Search
                search_tool = DuckDuckGoSearchRun()
                with st.spinner("🔍 Searching the web..."):
                    search_results = search_tool.invoke(user_query)
                
                # Create a prompt that combines the search results with the user's question
                prompt_template = f"""
                You are a helpful assistant. Use the following real-time web search results to answer the user's question.
                
                Search Results: {search_results}
                
                User Question: {user_query}
                """
                with st.spinner("💭 Analyzing results..."):
                    response = llm.invoke([HumanMessage(content=prompt_template)])
                    final_answer = response.content

            elif mode == "RAG Mode":
                # Mode 3: Enterprise Document Retrieval
                if st.session_state.vector_store is None:
                    final_answer = "📄 Please upload a PDF document in the sidebar first so I can search your knowledge base. Once uploaded, I'll be able to answer questions based on its content."
                else:
                    with st.spinner("📚 Searching documents..."):
                        # Retrieve top chunks related to the query
                        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                        relevant_docs = retriever.invoke(user_query)
                        context = "\n\n".join([doc.page_content for doc in relevant_docs])
                        
                    # Create a prompt that uses the retrieved document context
                    prompt_template = f"""
                    You are a helpful assistant answering questions based on enterprise documents. 
                    Use ONLY the following retrieved context to answer the question. If you don't know the answer based on the context, say so.
                    
                    Context: {context}
                    
                    User Question: {user_query}
                    """
                    with st.spinner("🧠 Generating answer..."):
                        response = llm.invoke([HumanMessage(content=prompt_template)])
                        final_answer = response.content

            # Display and save the final output
            st.markdown(final_answer)
            st.session_state.chat_history.append(AIMessage(content=final_answer))
            
        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")