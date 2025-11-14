import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
google_api = os.getenv("GOOGLE_API_KEY")

# Configure Gemini model
genai.configure(api_key=google_api)
model = genai.GenerativeModel(model_name="gemini-1.5-flash")

# Extract text from PDFs
def pdf_texts(pdfs):
    text = ""
    for pdf in pdfs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

# Split text into chunks
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=500
    )
    return splitter.split_text(text)

# Create FAISS vector store
def create_vectors(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=google_api
    )
    vectordb = FAISS.from_texts(chunks, embeddings)
    vectordb.save_local("faiss_index")

# Search in FAISS
def search_query(query):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=google_api
    )
    vectordb = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectordb.similarity_search(query, k=5)

# Gemini Response
def gemini_response(question, context):
    prompt = f"""
    Use the context below to answer the question clearly.
    If answer is not available, say "Information not found in uploaded PDFs".

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """

    response = model.generate_content(prompt)

    # For safety (Gemini sometimes changes structure)
    try:
        return response.text
    except:
        return response.candidates[0].content.parts[0].text


# Streamlit UI
st.title("📘 AI PDF Search with Gemini + LangChain")

uploaded_files = st.file_uploader("Upload PDF Files", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    st.success(f"Uploaded {len(uploaded_files)} PDF(s)")

    with st.spinner("Extracting text..."):
        full_text = pdf_texts(uploaded_files)

    with st.spinner("Splitting text..."):
        chunks = split_text(full_text)

    with st.spinner("Creating embeddings & FAISS index..."):
        create_vectors(chunks)

    st.success("PDFs processed and ready for search!")

query = st.text_input("Ask a question from your PDFs:")

if query:
    with st.spinner("Searching and generating answer..."):
        docs = search_query(query)
        context = " ".join([doc.page_content for doc in docs])
        answer = gemini_response(query, context)

    st.subheader("💡 Answer:")
    st.write(answer)
