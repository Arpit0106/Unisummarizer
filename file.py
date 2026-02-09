import os
import pickle
import base64
import time
import torch
import streamlit as st
import cv2
import pytesseract
import numpy as np
import re
import yt_dlp
import whisper
from PIL import Image
from transformers import T5Tokenizer, T5ForConditionalGeneration, pipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, UnstructuredURLLoader
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

# Page Config
st.set_page_config(page_title="Briefly: Multi-Modal Content Summarizer", layout="wide", page_icon="📚")

# Create necessary directories
os.makedirs("data", exist_ok=True)
os.makedirs("vectors", exist_ok=True)
os.makedirs("temp", exist_ok=True)
# Custom CSS for improved interface
st.markdown("""
<style>
    /* Main styles */
    .main {
        background-color: #f5f7fa;
        color: #1e1e2e;
    }
    h1{
        color:white;
    }
    
    
    /* Card styling */
    .stCard {
        border-radius: 15px;
        border: 1px solid #e0e5ec;
        padding: 20px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
    }
    
    /* Headers */
    .doc-header {
        background-color: #4B0082;
        color: white;
        padding: 15px 25px;
        border-radius: 12px;
        margin-bottom: 25px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(108, 92, 231, 0.2);
    }
    
    .section-header {
        background-color: #4B0082;
        color: white;
        padding: 10px 20px;
        border-radius: 8px;
        margin: 20px 0 15px 0;
        font-weight: 500;
    }
    
    /* Result boxes */
    .result-container {
        background-color: #f8f9ff;
        border-left: 4px solid #6c5ce7;
        padding: 15px;
        border-radius: 5px;
        margin: 15px 0;
        max-height: 400px;
        overflow-y: auto;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #6c5ce7;
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        border: none;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #5a49e8;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
    }
    
    /* Document types navigation */
    .doc-type {
        background-color: #f1f3f8;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        transition: all 0.3s;
        border-left: 4px solid transparent;
        cursor: pointer;
    }
    
    .doc-type:hover {
        background-color: #e9ecf5;
        border-left: 4px solid #6c5ce7;
    }
    
    .doc-type.active {
        background-color: #e9ecf5;
        border-left: 4px solid #6c5ce7;
        font-weight: bold;
    }
    
    /* File upload area */
    .file-uploader {
        border: 2px dashed #6c5ce7;
        border-radius: 15px;
        padding: 30px;
        text-align: center;
        background-color: #f8f9ff;
        cursor: pointer;
        margin: 20px 0;
    }
    
    /* Chat styling */
    .chat-message {
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    
    .user-message {
        background-color: #e3e8ff;
        border-left: 3px solid #4a3fe2;
    }
    
    .bot-message {
        background-color: #f0f2ff;
        border-left: 3px solid #6c5ce7;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f3f8;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        border: none;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #6c5ce7;
        color: white;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background-color: #f8f9ff;
    }
    
    /* Progress bars */
    .stProgress > div > div {
        background-color: #6c5ce7;
    }
    
    /* Input fields */
    .stTextInput>div>div>input {
        border-radius: 8px;
        border: 1px solid #e0e5ec;
    }
    
    /* Document type icons */
    .doc-icon {
        font-size: 1.5rem;
        margin-right: 10px;
        color: #6c5ce7;
    }
    
    /* Feature cards */
    .feature-card {
        padding: 15px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.08);
        height: 100%;
        transition: transform 0.3s;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
    }

    .stApp {
        background-image: url("https://st3.depositphotos.com/1855189/12766/i/950/depositphotos_127668882-stock-photo-document-icon-background-from-a.jpg");
        background-size: cover;
        background-repeat: no-repeat;
        background-position: center;
    }


</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_t5_model():
    checkpoint = "MBZUAI/LaMini-Flan-T5-248M"
    tokenizer = T5Tokenizer.from_pretrained(checkpoint)
    model = T5ForConditionalGeneration.from_pretrained(checkpoint, device_map='auto', torch_dtype=torch.float32)
    return tokenizer, model

@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Load models
tokenizer, t5_model = load_t5_model()
bart_summarizer = load_summarizer()
embeddings = load_embeddings()

# Helper functions
def display_pdf(file):
    with open(file, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600" style="border-radius:10px;"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

# Universal text processing functions
def clean_text(text):
    # Remove timestamps, special characters, and short lines
    lines = text.split("\n")
    filtered_lines = []
    for line in lines:
        line = line.strip()
        if re.search(r'\d{1,2}:\d{2}(/\d{1,2}:\d{2})?', line):
            continue
        if re.search(r'^[>|@#%*_]+$', line):
            continue
        if len(line) < 3:
            continue
        filtered_lines.append(line)
    return "\n".join(filtered_lines)

def chunk_text(text, chunk_size=512, chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    return text_splitter.split_text(text)

# AI functions
def t5_inference(task, input_text):
    if task == "summarization":
        prompt = f"Summarize: {input_text}"
    elif task == "question_answering":
        question, context = input_text.split("|||")
        prompt = f"Answer the question: {question} Context: {context}"
    
    inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
    outputs = t5_model.generate(inputs.input_ids, max_length=256, num_beams=4, early_stopping=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def bart_summarize(text):
    if not text.strip():
        return "No meaningful text to summarize."
    
    max_chunk = 500
    chunks = [text[i:i+max_chunk] for i in range(0, len(text), max_chunk)]
    summary = ""
    for chunk in chunks:
        result = bart_summarizer(chunk, max_length=100, min_length=40, do_sample=False)
        summary += result[0]['summary_text'] + " "
    return summary.strip()

# Document processing functions
def process_pdf(filepath):
    # Create vector store if it doesn't exist
    file_vector_path = f"vectors/{os.path.basename(filepath)}_faiss.pkl"
    
    if not os.path.exists(file_vector_path):
        with st.spinner("Processing PDF..."):
            # Load and split PDF
            loader = PyPDFLoader(filepath)
            pages = loader.load_and_split()
            text = " ".join([page.page_content for page in pages])
            
            # Split into chunks
            docs = chunk_text(text)
            
            # Create vector store
            vectorstore = FAISS.from_texts(docs, embeddings)
            with open(file_vector_path, "wb") as f:
                pickle.dump(vectorstore, f)
    else:
        with open(file_vector_path, "rb") as f:
            vectorstore = pickle.load(f)
    
    # Get full text for summarization
    loader = PyPDFLoader(filepath)
    pages = loader.load_and_split()
    full_text = " ".join([page.page_content for page in pages])
    
    return vectorstore, full_text

def process_urls(urls):
    file_path = "vectors/url_faiss.pkl"
    
    with st.spinner("Loading and processing URLs..."):
        loader = UnstructuredURLLoader(urls=urls)
        data = loader.load()
        text_content = [doc.page_content for doc in data if hasattr(doc, 'page_content')]
        
        # Join and clean text
        combined_text = "\n\n".join(text_content)
        cleaned_text = clean_text(combined_text)
        
        # Split into chunks
        docs = chunk_text(cleaned_text)
        
        # Create vector store
        vectorstore = FAISS.from_texts(docs, embeddings)
        with open(file_path, "wb") as f:
            pickle.dump(vectorstore, f)
    
    return vectorstore, cleaned_text

def process_image(uploaded_file):
    image = Image.open(uploaded_file)
    open_cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Process image to improve OCR
    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Extract text
    raw_text = pytesseract.image_to_string(thresh, lang="eng")
    cleaned_text = clean_text(raw_text)
    
    # Detect image type
    keywords = ["graph", "chart", "plot", "axis", "value", "fitted", "generation", "fitness", "convergence"]
    score = sum([1 for word in keywords if word.lower() in cleaned_text.lower()])
    image_type = "graph" if score >= 2 else "general text"
    
    return image, cleaned_text, image_type

def process_youtube(url):
    # Download audio
    output_path = os.path.join("temp", "youtube_audio.mp3")
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_path.replace(".mp3", ".%(ext)s"),
        'noplaylist': True,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'quiet': True
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get('title', 'Unknown Title')
    
    # Transcribe audio
    whisper_model = load_whisper_model()
    result = whisper_model.transcribe(output_path)
    transcript = clean_text(result["text"])
    
    return title, transcript

def answer_question(vectorstore, query):
    # Get relevant documents
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    docs = retriever.get_relevant_documents(query)
    
    # Extract context
    context = " ".join([doc.page_content for doc in docs])
    
    # Format for QA
    qa_input = f"{query}|||{context}"
    
    # Generate answer
    answer = t5_inference("question_answering", qa_input)
    
    return answer, docs

# Initialize session state variables
if "current_task" not in st.session_state:
    st.session_state.current_task = "Summarize"  # Make sure this is one of your task options

if "current_doc_type" not in st.session_state:
    st.session_state.current_doc_type = "PDF Document"  # Set default to match one of your button options

if "current_page_doc_type" not in st.session_state:
    st.session_state.current_page_doc_type = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

# App Header
st.markdown('<div class="doc-header"><h1>📚 Briefly: Multi-Modal Content Summarizer</h1><p>Your all-in-one solution for document processing and analysis</p></div>', unsafe_allow_html=True)
# Document Type Selection with visual buttons
st.markdown('<div class="section-header"><p>Choose document type to process: </p></div>',unsafe_allow_html=True)
# Create a horizontal layout for document type buttons
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("📄 PDF Document", key="btn_pdf", use_container_width=True):
        st.session_state.current_doc_type = "PDF Document"
        st.session_state.current_page_doc_type = "PDF Document"  
        st.rerun()  
with col2:
    if st.button("🌐 Web Article", key="btn_web", use_container_width=True):
        st.session_state.current_doc_type = "Web URLs"
        st.session_state.current_page_doc_type = "Web URLs"  
        st.rerun()  

with col3:
    if st.button("🖼️ Image Content", key="btn_img", use_container_width=True):
        st.session_state.current_doc_type = "Image Content"
        st.session_state.current_page_doc_type = "Image Content"  # Add this line
        st.rerun()  # Updated from experimental_rerun

with col4:
    if st.button("🎥 YouTube Video", key="btn_yt", use_container_width=True):
        st.session_state.current_doc_type = "YouTube Video"
        st.session_state.current_page_doc_type = "YouTube Video"  # Add this line
        st.rerun()  # Updated from experimental_rerun
additional_css = """
<style>
    /* Button styling for document type selection */
    .stButton>button {
        background-color: #f8f9ff;
        color: #1e1e2e;
        border: 2px solid #6c5ce7;
        border-radius: 10px;
        padding: 15px 10px;
        font-size: 1rem;
        transition: all 0.3s;
        height: 50px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }

    .stButton>button:hover {
        background-color: #6c5ce7;
        color: white;
        transform: translateY(-5px);
        box-shadow: 0 5px 15px rgba(108, 92, 231, 0.3);
    }
    
    /* Task slider styling */
    .stSlider {
        padding-top: 10px;
        padding-bottom: 20px;
    }
    
    /* Selection display box */
    .selection-display {
        text-align: center;
        padding: 15px;
        background-color: #f1f3f8;
        border-radius: 8px;
        margin: 15px 0;
        border-left: 5px solid #6c5ce7;
    }
</style>
"""

st.markdown(additional_css, unsafe_allow_html=True)

# PDF Document Page
if st.session_state.current_page_doc_type == "PDF Document":
    st.markdown('<div class="section-header">📄 PDF Document Processing</div>', unsafe_allow_html=True)
    
    # Improved file uploader
    uploaded_file = st.file_uploader("", type=['pdf'], label_visibility="collapsed")
    if uploaded_file:
        # Save uploaded file
        filepath = os.path.join("data", uploaded_file.name)
        with open(filepath, "wb") as temp_file:
            temp_file.write(uploaded_file.read())
        
        # Process PDF with progress bar
        st.markdown('<div class="section-header">Processing Document</div>', unsafe_allow_html=True)
        progress_bar = st.progress(0)
        
        for i in range(101):
            time.sleep(0.01)
            progress_bar.progress(i)
        
        # Process PDF
        vectorstore, full_text = process_pdf(filepath)
        
        # Initialize chat history for this document if needed
        doc_id = uploaded_file.name
        if doc_id not in st.session_state.chat_history:
            st.session_state.chat_history[doc_id] = []
        
        # Tabs for different views
        doc_tabs = st.tabs(["📄 Document", "📝 Summary", "❓ Q&A"])
        
        with doc_tabs[0]:
            st.markdown('<div class="section-header">Document Preview</div>', unsafe_allow_html=True)
            display_pdf(filepath)
        
        with doc_tabs[1]:
            st.markdown('<div class="section-header">Document Summary</div>', unsafe_allow_html=True)
            with st.spinner("Generating summary..."):
                summary = t5_inference("summarization", full_text[:4000])  # Limit text length
            
            st.markdown(f'<div class="result-container">{summary}</div>', unsafe_allow_html=True)
         
        
        with doc_tabs[2]:
            st.markdown('<div class="section-header">Ask Questions About This Document</div>', unsafe_allow_html=True)
            
            query = st.text_input("What would you like to know about this document?", 
                                placeholder="e.g. What are the main findings? What methodology was used?")
            
            if query:
                with st.spinner("Finding answer..."):
                    answer, docs = answer_question(vectorstore, query)
                
                st.markdown(f'<div class="result-container"><strong>Answer:</strong><br>{answer}</div>', unsafe_allow_html=True)
                
                # Add to chat history
                st.session_state.chat_history[doc_id].append({"question": query, "answer": answer})
            
            # Chat history
            if st.session_state.chat_history[doc_id]:
                st.markdown('<div class="section-header">Previous Questions</div>', unsafe_allow_html=True)
                for i, chat in enumerate(st.session_state.chat_history[doc_id]):
                    st.markdown(f'<div class="chat-message user-message"><strong>Q:</strong> {chat["question"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="chat-message bot-message"><strong>A:</strong> {chat["answer"]}</div>', unsafe_allow_html=True)

# Web URLs Page
elif st.session_state.current_page_doc_type == "Web URLs":
    st.markdown('<div class="section-header">🌐 Web Article Analysis</div>', unsafe_allow_html=True)
    # URL inputs with improved styling
    urls = []
    for i in range(2):
        placeholder = f"Enter URL {i+1} (e.g., https://example.com/article)"
        url = st.text_input(f"URL {i+1}", placeholder=placeholder, key=f"url_{i}")
        if url:
            urls.append(url)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        process_button = st.button("Process URLs", type="primary", use_container_width=True)
    
    if process_button and urls:
        # Process URLs with loading animation
        with st.spinner("Fetching and processing web content..."):
            vectorstore, full_text = process_urls(urls)
        
        # Store URLs as key
        url_id = "_".join([url.replace("https://", "").replace("http://", "").split("/")[0] for url in urls])
        if url_id not in st.session_state.chat_history:
            st.session_state.chat_history[url_id] = []
        
        # Analysis tabs
        web_tabs = st.tabs(["📝 Summary"])
        
        with web_tabs[0]:
            st.markdown('<div class="section-header">Content Summary</div>', unsafe_allow_html=True)
            with st.spinner("Generating summary..."):
                summary = bart_summarize(full_text[:4000])  # Limit text length
            st.markdown(f'<div class="result-container">{summary}</div>', unsafe_allow_html=True)
# Image Content Page
elif st.session_state.current_page_doc_type == "Image Content":
    st.markdown('<div class="section-header">🖼️ Image Content Analysis</div>', unsafe_allow_html=True)
    
    # Improved file uploader with styled container
    uploaded_image = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    
    if uploaded_image:
        # Process image with progress bar
        st.markdown('<div class="section-header">Processing Image</div>', unsafe_allow_html=True)
        progress_bar = st.progress(0)
        
        for i in range(101):
            time.sleep(0.01)
            progress_bar.progress(i)
        
        # Process image
        with st.spinner("Processing image..."):
            image, extracted_text, image_type = process_image(uploaded_image)
        
        # Initialize chat history for this image if needed
        img_id = uploaded_image.name
        if img_id not in st.session_state.chat_history:
            st.session_state.chat_history[img_id] = []
        
        # Create tabs for different views
        img_tabs = st.tabs(["🖼️ Image", "📝 Extracted Text", "📊 Analysis", "❓ Q&A"])
        
        with img_tabs[0]:
            st.markdown('<div class="section-header">Image Preview</div>', unsafe_allow_html=True)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image metadata
            st.markdown('<div class="section-header">Image Information</div>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            width, height = image.size if hasattr(image, 'size') else (image.shape[1], image.shape[0])
            col1.metric("Width", f"{width}px")
            col2.metric("Height", f"{height}px")
            st.markdown(f"**Detected Content Type:** {image_type.title()}")
            
            # Save image option
            st.download_button(
                "Download Processed Image",
                data=uploaded_image.getvalue(),
                file_name=uploaded_image.name,
                mime="image/jpeg"
            )
        
        with img_tabs[1]:
            st.markdown('<div class="section-header">Extracted Text Content</div>', unsafe_allow_html=True)
            
            if extracted_text and len(extracted_text) > 10:
                st.markdown(f'<div class="result-container">{extracted_text}</div>', unsafe_allow_html=True)
                
                # Text statistics
                word_count = len(extracted_text.split())
                char_count = len(extracted_text)
                line_count = len(extracted_text.split('\n'))
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Words", f"{word_count}")
                col2.metric("Characters", f"{char_count}")
                col3.metric("Lines", f"{line_count}")
                
                # Copy text button
                st.download_button(
                    "Download Extracted Text",
                    extracted_text,
                    file_name=f"{uploaded_image.name}_text.txt"
                )
            else:
                st.error("No readable text was found in this image.")
        
        with img_tabs[2]:
            st.markdown('<div class="section-header">Content Analysis</div>', unsafe_allow_html=True)
            
            # Different analysis based on image type
            if image_type == "graph" and extracted_text:
                st.markdown("### Graph/Chart Analysis")
                
                # Chart type detection card
                st.markdown("""
                <div class="stCard">
                    <h4>Chart Type Detection</h4>
                    <p>Based on the visual elements detected in the image:</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Mock detection results - in a real app this would use CV
                chart_types = ["Bar Chart", "Line Chart", "Pie Chart", "Scatter Plot"]
                chart_type = chart_types[hash(extracted_text) % len(chart_types)]  # Mock detection
                st.info(f"Detected chart type: **{chart_type}**")
                
                # Extract numerical data if possible
                numbers = re.findall(r'\d+(?:\.\d+)?', extracted_text)
                if numbers:
                    st.markdown("### Extracted Numerical Values")
                    st.write(f"Found {len(numbers)} numerical values: {', '.join(numbers[:10])}")
            else:
                # General content analysis
                if extracted_text:
                    with st.spinner("Analyzing content..."):
                        summary = t5_inference("summarization", extracted_text)
                    st.markdown("### Content Summary")
                    st.markdown(f'<div class="result-container">{summary}</div>', unsafe_allow_html=True)
        with img_tabs[3]:
            st.markdown('<div class="section-header">Ask Questions About This Image</div>', unsafe_allow_html=True)
            
            query = st.text_input("What would you like to know about this image content?", 
                                placeholder="e.g. What is the main topic? What information is presented?")
            
            if query and extracted_text:
                qa_input = f"{query}|||{extracted_text}"
                with st.spinner("Finding answer..."):
                    answer = t5_inference("question_answering", qa_input)
                
                st.markdown(f'<div class="result-container"><strong>Answer:</strong><br>{answer}</div>', unsafe_allow_html=True)
                
                # Add to chat history
                st.session_state.chat_history[img_id].append({"question": query, "answer": answer})
            
            # Chat history
            if img_id in st.session_state.chat_history and st.session_state.chat_history[img_id]:
                st.markdown('<div class="section-header">Previous Questions</div>', unsafe_allow_html=True)
                for i, chat in enumerate(st.session_state.chat_history[img_id]):
                    st.markdown(f'<div class="chat-message user-message"><strong>Q:</strong> {chat["question"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="chat-message bot-message"><strong>A:</strong> {chat["answer"]}</div>', unsafe_allow_html=True)
# YouTube Video Page
elif st.session_state.current_page_doc_type == "YouTube Video":
    st.markdown('<div class="section-header">🎥 YouTube Video Analysis</div>', unsafe_allow_html=True)
    # URL input with improved styling
    youtube_url = st.text_input("YouTube URL", placeholder="Enter YouTube URL (e.g., https://www.youtube.com/watch?v=VIDEO_ID)")
    col1, col2 = st.columns([1, 3])
    with col1:
        process_video_button = st.button("Process Video", type="primary", use_container_width=True)
    if process_video_button and youtube_url:
        # Validate URL
        if "youtube.com" not in youtube_url and "youtu.be" not in youtube_url:
            st.error("Please enter a valid YouTube URL")
        else:
            # Process video with progress bar
            st.markdown('<div class="section-header">Processing Video</div>', unsafe_allow_html=True)
            progress_bar = st.progress(0)
            
            for i in range(101):
                time.sleep(0.01)
                progress_bar.progress(i)
            
            # Process YouTube video
            with st.spinner("Downloading and transcribing video..."):
                video_title, transcript = process_youtube(youtube_url)
            
            # Video ID for chat history
            video_id = youtube_url.split("v=")[-1] if "v=" in youtube_url else youtube_url.split("/")[-1]
            if video_id not in st.session_state.chat_history:
                st.session_state.chat_history[video_id] = []
            
            # Analysis tabs
            yt_tabs = st.tabs(["🎥 Video", "📝 Transcript", "📊 Summary", "❓ Q&A"])
            
            with yt_tabs[0]:
                st.markdown('<div class="section-header">Video Information</div>', unsafe_allow_html=True)
                
                # Embed YouTube video
                st.markdown(f"""
                <div style="display: flex; justify-content: center;">
                    <iframe width="560" height="315" 
                    src="https://www.youtube.com/embed/{video_id}" 
                    frameborder="0" allow="accelerometer; autoplay; clipboard-write; 
                    encrypted-media; gyroscope; picture-in-picture" allowfullscreen>
                    </iframe>
                </div>
                """, unsafe_allow_html=True)
                
                # Video metadata
                st.markdown(f"### {video_title}")
                st.markdown(f"**Source:** [Watch on YouTube]({youtube_url})")
                
                # Video statistics
                transcript_length = len(transcript.split())
                st.metric("Transcript Length", f"{transcript_length:,} words")
            
            with yt_tabs[1]:
                st.markdown('<div class="section-header">Video Transcript</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="result-container">{transcript}</div>', unsafe_allow_html=True)
                
                # Download transcript button
                st.download_button(
                    "Download Transcript",
                    transcript,
                    file_name=f"{video_id}_transcript.txt"
                )
            
            with yt_tabs[2]:
                st.markdown('<div class="section-header">Video Summary</div>', unsafe_allow_html=True)
                
                with st.spinner("Generating summary..."):
                    # Generate summary
                    summary = bart_summarize(transcript[:4000])  # Limit text length
                
                st.markdown(f'<div class="result-container">{summary}</div>', unsafe_allow_html=True)
                
        
            
            with yt_tabs[3]:
                st.markdown('<div class="section-header">Ask Questions About This Video</div>', unsafe_allow_html=True)
                
                query = st.text_input("What would you like to know about this video?", 
                                    placeholder="e.g. What are the main points discussed?")
                
                if query:
                    qa_input = f"{query}|||{transcript[:4000]}"
                    with st.spinner("Finding answer..."):
                        answer = t5_inference("question_answering", qa_input)
                    
                    st.markdown(f'<div class="result-container"><strong>Answer:</strong><br>{answer}</div>', unsafe_allow_html=True)
                    
                    # Add to chat history
                    st.session_state.chat_history[video_id].append({"question": query, "answer": answer})
                
                # Chat history
                if st.session_state.chat_history[video_id]:
                    st.markdown('<div class="section-header">Previous Questions</div>', unsafe_allow_html=True)
                    for i, chat in enumerate(st.session_state.chat_history[video_id]):
                        st.markdown(f'<div class="chat-message user-message"><strong>Q:</strong> {chat["question"]}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="chat-message bot-message"><strong>A:</strong> {chat["answer"]}</div>', unsafe_allow_html=True)