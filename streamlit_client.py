
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RAG AI Teaching Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 RAG AI Teaching Assistant")
st.caption("Ask questions from your video lecture materials.")

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous conversation
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View retrieved lecture sources"):
                for source in message["sources"]:
                    st.write(f"**{source['title']}**")
                    st.write(
                        f"Timestamp: {source['start']} - "
                        f"{source['end']} seconds"
                    )
                    st.write(source["text"])
                    st.write(
                        f"Similarity: {source['score']:.4f}"
                    )

# Question input
question = st.chat_input("Ask something about your lectures...")

if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Call FastAPI
    with st.chat_message("assistant"):

        with st.spinner("Searching lecture content..."):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "top_k": 5
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]
                sources = result["retrieved_chunks"]

                st.markdown(answer)

                with st.expander("View retrieved lecture sources"):
                    for source in sources:
                        st.write(f"**{source['title']}**")
                        st.write(
                            f"Timestamp: {source['start']} - "
                            f"{source['end']} seconds"
                        )
                        st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.RequestException as e:

                error_message = f"API connection failed: {e}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })

# Sidebar
with st.sidebar:
    st.header("Settings")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Check API status"):
        try:
            health = requests.get(
                f"{API_URL}/health",
                timeout=5
            )
            st.write(health.json())
        except requests.exceptions.RequestException:
            st.error("FastAPI server is unavailable.")

