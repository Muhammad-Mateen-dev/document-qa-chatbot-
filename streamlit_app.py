# Import Streamlit for building the web interface
import streamlit as st

# Configure the page - title, icon, and wide layout
st.set_page_config(
    page_title="Document Q&A Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Import our existing functions from app.py
from app import extract_text_from_pdf, clean_text, split_text_into_chunks, store_chunks_in_db, search_relevant_chunks, generate_answer, load_embedder

# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Tracks WHICH chat to display: an index into chat_history. None = show latest.
if "selected_index" not in st.session_state:
    st.session_state.selected_index = None

# Sidebar with branding, instructions, and chat history
with st.sidebar:
    st.header("🤖 Document Q&A Chatbot")
    st.caption("Made by Muhammad Mateen")
    st.divider()
    st.markdown("### How to use:")
    st.markdown("""
    1. Upload a PDF document
    2. Wait for processing to complete
    3. Type your question below
    4. Get an instant answer
    """)
    st.divider()
    st.markdown("*Powered by free, open-source AI models*")
    st.divider()

    # Show chat history as clickable buttons (most recent first)
    st.markdown("### 🕘 Chat History")
    if st.session_state.chat_history:
        total = len(st.session_state.chat_history)
        for display_position, real_index in enumerate(range(total - 1, -1, -1)):
            chat = st.session_state.chat_history[real_index]
            preview = chat['question'][:40] + "..." if len(chat['question']) > 40 else chat['question']
            if st.button(preview, key=f"history_btn_{real_index}"):
                st.session_state.selected_index = real_index

        st.divider()
        if st.button("🗑 Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.selected_index = None
            st.rerun()
    else:
        st.caption("No questions asked yet")

# Set the page title
st.title("🤖 Document Q&A Chatbot")
st.caption("Made by Muhammad Mateen")

# File uploader widget
uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")

if uploaded_file is not None:
    with open("temp_uploaded.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("File uploaded successfully!")

    with st.spinner("Processing document..."):
        text = extract_text_from_pdf("temp_uploaded.pdf")
        text = clean_text(text)
        chunks = split_text_into_chunks(text)
        collection = store_chunks_in_db(chunks)
        embedder = load_embedder()

    st.success(f"Document processed! {len(chunks)} chunks created.")

    # Use a form so the question only submits when the button is clicked
    # (this prevents the text box from re-triggering on every rerun)
    with st.form(key="question_form"):
        query = st.text_input("Ask a question about the document:")
        submitted = st.form_submit_button("Ask")

    if submitted and query:
        with st.spinner("Finding answer..."):
            relevant_chunks = search_relevant_chunks(collection, query, embedder)
            answer = generate_answer(query, relevant_chunks)

        new_chat = {
            "question": query,
            "answer": answer,
            "sources": relevant_chunks
        }
        st.session_state.chat_history.append(new_chat)
        # Point to the newly added chat (it's the last index now)
        st.session_state.selected_index = len(st.session_state.chat_history) - 1

    # Decide what to display based on selected_index
    display_chat = None
    if st.session_state.chat_history:
        if st.session_state.selected_index is not None:
            display_chat = st.session_state.chat_history[st.session_state.selected_index]
        else:
            display_chat = st.session_state.chat_history[-1]

    if display_chat:
        st.divider()
        st.markdown(f"**Q:** {display_chat['question']}")
        st.write("### Answer:")
        st.write(display_chat['answer'])
        with st.expander("See source text used"):
            for chunk in display_chat['sources']:
                st.write(chunk.replace("\n", " "))