import asyncio
import streamlit as st
import PyPDF2
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
 
# Ensure an event loop exists for the current thread
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())
 
# Load environment variables
load_dotenv()
 
# Initialize models
@st.cache_resource
def initialize_models():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    return llm, embeddings
 
model, embeddings = initialize_models()
 
# Initialize session state variables
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [SystemMessage(content="You are a helpful AI assistant that can answer questions based on provided documents and general knowledge.")]
 
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
 
if "document_processed" not in st.session_state:
    st.session_state.document_processed = False
 
if "document_name" not in st.session_state:
    st.session_state.document_name = ""
 
# Helper functions
def extract_pdf_content(uploaded_file):
    """Extract text content from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        content = ""
        for page in pdf_reader.pages:
            content += page.extract_text() + "\n"
        return content
    except Exception as e:
        st.error(f" Error reading PDF: {str(e)}")
        return None
 
def create_text_chunks(text, chunk_size=1000, chunk_overlap=200):
    """Split text into chunks for processing"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    return chunks
 
def create_vector_store(text_chunks):
    """Create and return a FAISS vector store from text chunks"""
    try:
        documents = [Document(page_content=chunk) for chunk in text_chunks]
        vector_store = FAISS.from_documents(documents, embeddings)
        return vector_store
    except Exception as e:
        st.error(f" Error creating vector store: {str(e)}")
        return None
 
def generate_response_with_context(query, vector_store, chat_history):
    """Generate response using retrieved context"""
    if vector_store:
        docs = vector_store.similarity_search(query, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        prompt = f"""Based on the following context from the uploaded document, please answer the user's question. If the answer cannot be found in the context, please say so and provide a general response if possible.
 
Context:
{context}
 
Question: {query}
 
Please provide a comprehensive and accurate answer based on the context provided."""
    else:
        prompt = f"""You can upload a PDF file, and I will process it to generate a summary or quiz based on your request.
If you haven't uploaded a file yet, please do so using the file uploader in the sidebar."""
   
    # Create a new message list for this query
    messages = chat_history + [HumanMessage(content=prompt)]
   
    try:
        result = model.invoke(messages)
        return result.content
    except Exception as e:
        st.error(f" Error generating response: {str(e)}")
        return "I apologize, but I encountered an error while generating the response."
 
# Streamlit UI
st.markdown("""
<div style="background-color: #4CAF50; padding: 20px; border-radius: 10px; text-align: center; color: white;">
    <h1 style="margin: 0;"> Enhanced PDF Chatbot</h1>
    <p style="margin: 0;">Upload a PDF and interact with AI to generate a summary or quiz</p>
</div>
""", unsafe_allow_html=True)
 
# Sidebar for file uploader
with st.sidebar:
    st.markdown("###  Upload PDF")
    uploaded_file = st.file_uploader("Choose a file", type=["pdf"])
 
    if uploaded_file:
        with st.spinner("Processing and creating embeddings..."):
            content = extract_pdf_content(uploaded_file)
            if content:
                chunks = create_text_chunks(content)
                vector_store = create_vector_store(chunks)
               
                if vector_store:
                    st.session_state.vector_store = vector_store
                    st.session_state.document_processed = True
                    st.session_state.document_name = uploaded_file.name
                    st.success(f" Successfully processed '{uploaded_file.name}' and created knowledge base!")
                   
                    # Show document preview
                    with st.expander(" Document Preview (First 500 characters)"):
                        st.text(content[:500] + "..." if len(content) > 500 else content)
 
# Display chat history above the input box
for message in st.session_state.chat_history[1:]:  # Skip system message
    if isinstance(message, HumanMessage):
        st.chat_message("user").write(message.content)
    elif isinstance(message, AIMessage):
        st.chat_message("assistant").write(message.content)
 
# User input
st.markdown("---")
user_input = st.chat_input("Ask a question about your document or anything else:")
 
# Process user input when "Enter" is pressed
if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.chat_message("user").write(user_input)
   
    with st.spinner("Generating response..."):
        response = generate_response_with_context(user_input, st.session_state.vector_store, st.session_state.chat_history[:-1])
        st.session_state.chat_history.append(AIMessage(content=response))
        st.chat_message("assistant").write(response)
 
# Clear session state when user quits
if st.sidebar.button(" Clear Session"):
    st.session_state.chat_history = [SystemMessage(content="You are a helpful AI assistant that can answer questions based on provided documents and general knowledge.")]
    st.session_state.vector_store = None
    st.session_state.document_processed = False
    st.session_state.document_name = ""
    st.success("Session cleared!")