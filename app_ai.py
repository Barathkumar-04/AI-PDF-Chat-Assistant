"""AI PDF Chat Assistant Streamlit application."""

import json

import PyPDF2
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI PDF Chat Assistant",
    page_icon="📚",
    layout="wide"
)


# -----------------------------------
# CUSTOM UI
# -----------------------------------

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.stTextInput input {
    border-radius: 12px;
}

.stButton button {
    border-radius: 10px;
    font-weight: bold;
}

.chat-header {
    font-size: 32px;
    font-weight: bold;
    color: #2563eb;
}

.chat-subtitle {
    color: #64748b;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# APPLICATION TITLE
# -----------------------------------

st.markdown(
    '<div class="chat-header">📚 AI PDF Chat Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="chat-subtitle">'
    'Upload documents and chat with your AI assistant.'
    '</div>',
    unsafe_allow_html=True
)


# -----------------------------------
# SESSION STATE
# -----------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "document_signature" not in st.session_state:
    st.session_state.document_signature = None


# -----------------------------------
# LOAD AI MODEL
# -----------------------------------

@st.cache_resource
def load_qa_model():

    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base"
    )


with st.spinner("Loading AI model..."):
    qa_pipeline = load_qa_model()


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.header("📂 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.divider()

    st.header("💬 Chat Controls")

    if st.button("🗑️ Clear Chat History"):

        st.session_state.chat_history = []

        st.rerun()

    if st.button("🔄 Reset Documents"):

        st.session_state.pdf_chunks = []

        st.session_state.document_names = []

        st.session_state.document_signature = None

        st.session_state.chat_history = []

        st.rerun()

    st.divider()

    st.info(
        "Upload one or more PDFs and ask questions "
        "about their contents."
    )


# -----------------------------------
# PROCESS PDF DOCUMENTS
# -----------------------------------

if uploaded_files:

    current_signature = tuple(
        (file.name, file.size)
        for file in uploaded_files
    )

    if current_signature != st.session_state.document_signature:

        st.session_state.chat_history = []

        st.session_state.pdf_chunks = []

        st.session_state.document_names = []

        all_chunks = []

        with st.spinner("Extracting PDF content..."):

            for uploaded_file in uploaded_files:

                try:

                    reader = PyPDF2.PdfReader(uploaded_file)

                    st.session_state.document_names.append(
                        uploaded_file.name
                    )

                    for page_number, page in enumerate(
                        reader.pages,
                        start=1
                    ):

                        text = page.extract_text()

                        if not text:
                            continue

                        text = text.strip()

                        chunk_size = 700

                        overlap = 150

                        start = 0

                        while start < len(text):

                            end = start + chunk_size

                            chunk_text = text[start:end]

                            all_chunks.append({

                                "text": chunk_text,

                                "source": uploaded_file.name,

                                "page": page_number

                            })

                            start += chunk_size - overlap

                except Exception as e:

                    st.error(
                        f"Could not process {uploaded_file.name}: {e}"
                    )

        st.session_state.pdf_chunks = all_chunks

        st.session_state.document_signature = current_signature

    # -----------------------------------
    # DOCUMENT STATUS
    # -----------------------------------

    st.success(
        f"📄 {len(st.session_state.document_names)} PDF(s) uploaded"
    )

    st.info(
        f"Extracted {len(st.session_state.pdf_chunks)} text chunks."
    )


# -----------------------------------
# DISPLAY DOCUMENTS
# -----------------------------------

if st.session_state.document_names:

    with st.expander("📂 Uploaded Documents"):

        for document in st.session_state.document_names:

            st.write(f"📄 {document}")


# -----------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------

st.subheader("💬 Conversation")

for chat in st.session_state.chat_history:

    with st.chat_message("user"):

        st.write(chat["question"])

    with st.chat_message("assistant"):

        st.write(chat["answer"])

        st.caption(
            "📄 Sources: " + chat["sources"]
        )


# -----------------------------------
# CHAT INPUT
# -----------------------------------

user_question = st.chat_input(
    "Ask a question about your PDF documents..."
)


# -----------------------------------
# PROCESS QUESTION
# -----------------------------------

if user_question:

    if not st.session_state.pdf_chunks:

        st.warning(
            "Please upload at least one PDF document first."
        )

    else:

        with st.chat_message("user"):

            st.write(user_question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    # -----------------------------------
                    # TF-IDF RETRIEVAL
                    # -----------------------------------

                    all_texts = [
                        chunk["text"]
                        for chunk in st.session_state.pdf_chunks
                    ]

                    vectorizer = TfidfVectorizer(
                        stop_words="english"
                    )

                    vectors = vectorizer.fit_transform(
                        all_texts + [user_question]
                    )

                    question_vector = vectors[-1]

                    document_vectors = vectors[:-1]

                    similarities = cosine_similarity(
                        question_vector,
                        document_vectors
                    ).flatten()

                    # -----------------------------------
                    # TOP 3 RELEVANT CHUNKS
                    # -----------------------------------

                    top_indices = similarities.argsort()[-3:][::-1]

                    relevant_chunks = [
                        st.session_state.pdf_chunks[index]
                        for index in top_indices
                        if similarities[index] > 0
                    ]

                    if not relevant_chunks:

                        st.warning(
                            "No relevant information was found "
                            "in the uploaded documents."
                        )

                    else:

                        relevant_text = "\n\n".join(
                            chunk["text"]
                            for chunk in relevant_chunks
                        )

                        # -----------------------------------
                        # FOLLOW-UP CONVERSATION CONTEXT
                        # -----------------------------------

                        previous_history = ""

                        for chat in st.session_state.chat_history[-3:]:

                            previous_history += (
                                f"Previous question: {chat['question']}\n"
                                f"Previous answer: {chat['answer']}\n\n"
                            )

                        # -----------------------------------
                        # GENERATE ANSWER
                        # -----------------------------------

                        prompt = f"""
Answer the question using the document context.

Rules:
- Give a clear and useful answer.
- Use simple professional English.
- Answer follow-up questions using the conversation history.
- Use document facts only.
- Do not invent information.
- If information is missing, say it is not available in the documents.

Conversation History:
{previous_history}

Document Context:
{relevant_text}

Question:
{user_question}

Answer:
"""

                        result = qa_pipeline(
                            prompt,
                            max_new_tokens=150,
                            do_sample=False,
                            truncation=True,
                            max_length=512
                        )

                        answer = result[0][
                            "generated_text"
                        ].strip()

                        # -----------------------------------
                        # PAGE REFERENCES
                        # -----------------------------------

                        sources = ", ".join(
                            f"{chunk['source']} (Page {chunk['page']})"
                            for chunk in relevant_chunks
                        )

                        # -----------------------------------
                        # DISPLAY ANSWER
                        # -----------------------------------

                        st.markdown(answer)

                        st.caption(
                            f"📄 Sources: {sources}"
                        )

                        # -----------------------------------
                        # DISPLAY CONTEXT
                        # -----------------------------------

                        with st.expander(
                            "🔍 View Retrieved PDF Context"
                        ):

                            for chunk in relevant_chunks:

                                st.markdown(
                                    f"**{chunk['source']} — "
                                    f"Page {chunk['page']}**"
                                )

                                st.write(chunk["text"])

                        # -----------------------------------
                        # SAVE CHAT
                        # -----------------------------------

                        st.session_state.chat_history.append({

                            "question": user_question,

                            "answer": answer,

                            "sources": sources

                        })

                except Exception as e:

                    st.error(
                        f"AI processing error: {e}"
                    )


# -----------------------------------
# DOWNLOAD CHAT HISTORY
# -----------------------------------

if st.session_state.chat_history:

    st.divider()

    chat_json = json.dumps(
        st.session_state.chat_history,
        indent=4
    )

    st.download_button(
        label="📥 Download Chat History",
        data=chat_json,
        file_name="pdf_chat_history.json",
        mime="application/json"
    )