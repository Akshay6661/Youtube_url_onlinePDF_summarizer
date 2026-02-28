import validators
import streamlit as st
import re

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    UnstructuredURLLoader,
    PyPDFLoader,
)




st.title("LangChain: Summarize Text From YT / Website / PDF")
st.subheader("AI-powered content summarizer")


# ---------------- SIDEBAR ----------------
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", type="password")

generic_url = st.text_input("Enter URL (YouTube / Website / PDF)")


# ---------------- PROMPT ----------------
prompt_template = """
Provide a detailed summary of the following content in approximately 300 words.

Content:
{text}
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)


# ---------------- HELPER: EXTRACT YOUTUBE VIDEO ID ----------------
def extract_video_id(url: str):
    patterns = [
        r"v=([0-9A-Za-z_-]{11})",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"youtube\.com\/shorts\/([0-9A-Za-z_-]{11})"
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


# ---------------- BUTTON ACTION ----------------
if st.button("Summarize Content"):

    if not groq_api_key:
        st.error("Please provide your Groq API Key.")
        st.stop()

    if not generic_url:
        st.error("Please enter a URL.")
        st.stop()

    if not validators.url(generic_url):
        st.error("Please enter a valid URL.")
        st.stop()

    try:
        with st.spinner("Loading content and generating summary..."):

            # ---------------- CREATE LLM ----------------
            llm = ChatGroq(
                model="llama-3.3-70b-versatile",
                groq_api_key=groq_api_key,
                temperature=0.3
            )

            chain = prompt | llm

            # ---------------- LOAD CONTENT ----------------

            # -------- YOUTUBE --------
            if "youtube.com" in generic_url or "youtu.be" in generic_url:

                video_id = extract_video_id(generic_url)

                if not video_id:
                    st.error("Could not extract YouTube video ID.")
                    st.stop()

                try:
                    ytt_api = YouTubeTranscriptApi()
                    transcript = ytt_api.fetch(video_id)
                    full_text = " ".join(chunk.text for chunk in transcript)
                except Exception as e:
                    st.error(f"Transcript not available: {e}")
                    st.stop()

            # -------- PDF --------
            elif generic_url.lower().endswith(".pdf"):

                loader = PyPDFLoader(generic_url)
                docs = loader.load()
                full_text = "\n\n".join(doc.page_content for doc in docs)

            # -------- WEBSITE --------
            else:

                loader = UnstructuredURLLoader(
                    urls=[generic_url],
                    headers={"User-Agent": "Mozilla/5.0"}
                )

                docs = loader.load()
                full_text = "\n\n".join(doc.page_content for doc in docs)

            if not full_text.strip():
                st.error("No readable content found at this URL.")
                st.stop()

            # ---------------- SPLIT TEXT ----------------
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=4000,
                chunk_overlap=500
            )

            chunks = splitter.split_text(full_text)

            # ---------------- SUMMARIZE CHUNKS ----------------
            summaries = []

            for chunk in chunks:
                result = chain.invoke({"text": chunk})
                summaries.append(result.content)

            final_summary = "\n\n".join(summaries)

            # ---------------- DISPLAY RESULT ----------------
            st.success("Summary Generated Successfully!")
            st.write(final_summary)

    except Exception as e:
        st.exception(e)