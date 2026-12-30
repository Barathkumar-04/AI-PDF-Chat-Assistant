# AI PDF Chat Assistant

An AI-powered PDF question-answering application built using
Streamlit, Python, Hugging Face Transformers, and TF-IDF retrieval.

## Features

- Upload multiple PDF documents
- Extract PDF text
- Retrieve the top 3 relevant text chunks
- Ask questions about PDF documents
- AI-generated answers using FLAN-T5
- Follow-up question support
- PDF source and page references
- Chat history
- Clear chat history
- Download conversation history
- Professional Streamlit interface

## Technologies

- Python
- Streamlit
- PyPDF2
- Hugging Face Transformers
- Google FLAN-T5 Base
- Scikit-learn
- TF-IDF
- Cosine Similarity

## Installation

Clone the repository:

    git clone YOUR_GITHUB_REPOSITORY

Navigate to the project directory:

    cd AI-PDF-Chat-Assistant

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app_ai.py

## AI Architecture

PDF Upload
    ↓
PDF Text Extraction
    ↓
Text Chunking
    ↓
TF-IDF Vectorization
    ↓
Top-3 Relevant Chunk Retrieval
    ↓
FLAN-T5 Answer Generation
    ↓
Answer + PDF Page References

## Future Improvements

- Semantic search using embeddings
- FAISS vector database
- OCR support for scanned PDFs
- Improved conversational memory
- Cloud deployment