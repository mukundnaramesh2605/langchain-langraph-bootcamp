# app.py
"""
Website Summarizer — LangChain + Groq
"""

import traceback
from io import BytesIO

import validators
import streamlit as st

from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import UnstructuredURLLoader


# ------------------ Streamlit App Cpip onfiguration ------------------
st.set_page_config(
    page_title="Website Summarizer — LangChain + Groq",
    page_icon="🦜",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Header
st.title("🦜 Website Summarizer — LangChain + Groq")
st.markdown(
    """
A lightweight Streamlit app that fetches text from a website and summarizes it using Groq (LLaMA).

**How to use:**
1. Paste a website URL (must be reachable and allow scraping).
2. Enter your Groq API key in the sidebar.
3. Choose summary length and options, then click **Summarize**.
"""
)

# ------------------ Sidebar (settings) ------------------
with st.sidebar:
    st.header("Settings")
    groq_api_key = st.text_input("Groq API Key", value="", type="password")
    summary_words = st.slider("Approx. summary length (words)", min_value=50, max_value=1000, value=300, step=50)
    show_extracted = st.checkbox("Show extracted page text before summarizing", value=False)
    chain_type = st.selectbox("Summarization chain type", options=["stuff", "map_reduce", "refine"], index=0)
    st.markdown("---")
    st.caption("This app summarizes websites only (no YouTube). Use responsibly and respect site robots.txt and copyright.")
    # Dev mode toggle
    dev_mode = st.checkbox("Dev mode (show debug)", value=False)

# Keep dev_mode in session_state for other places to inspect
st.session_state["dev_mode"] = dev_mode

# ------------------ Input area ------------------
generic_url = st.text_input("Website URL", placeholder="https://example.com/article-to-summarize", label_visibility="visible")

col1, col2 = st.columns([3, 1])
with col1:
    summarize_btn = st.button("Summarize website")
with col2:
    clear_btn = st.button("Clear")

if clear_btn:
    st.experimental_rerun()

# ------------------ Helpers ------------------
@st.cache_data(show_spinner=False)
def load_url_content(url: str):
    """
    Load website content using UnstructuredURLLoader and return list of LangChain docs.
    """
    loader = UnstructuredURLLoader(
        urls=[url],
        ssl_verify=False,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/116.0.0.0 Safari/537.36"
        },
    )
    docs = loader.load()
    return docs


def make_prompt(words: int) -> PromptTemplate:
    """
    Build a PromptTemplate. The summarization chain will supply the page text into the `{text}` variable.
    We bake the 'words' guidance directly into the template string so the chain only needs `text`.
    """
    template = (
        f"Provide a concise, clear summary of the following content in about {words} words.\n\n"
        "Content:\n{text}\n\n"
        "Include the key points and any conclusions. Keep the tone neutral."
    )
    # The chain will pass the page text as 'text', so the template only expects "text".
    return PromptTemplate(template=template, input_variables=["text"])


# ------------------ Main action ------------------
if summarize_btn:
    # Basic validation
    if not groq_api_key.strip():
        st.sidebar.error("Please enter your Groq API key in the sidebar.")
    elif not generic_url.strip():
        st.error("Please enter a website URL to summarize.")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL (make sure it includes http:// or https://).")
    else:
        try:
            with st.spinner("Fetching and processing the website..."):
                docs = load_url_content(generic_url)

            if not docs:
                st.error("No textual content could be extracted from the provided URL.")
            else:
                # Optionally show extracted text
                if show_extracted:
                    st.subheader("Extracted text (preview)")
                    preview = "\n\n".join([d.page_content[:5000] for d in docs])
                    st.text_area("Extracted content preview", value=preview, height=300)

                # Initialize LLM
                llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api_key)

                # Build prompt that only expects {text}
                prompt = make_prompt(summary_words)

                with st.spinner("Summarizing with Groq..."):
                    chain = load_summarize_chain(llm, chain_type=chain_type, prompt=prompt)

                    # Try the named-argument form first (most common for summarize chains),
                    # fallback to positional if necessary for compatibility.
                    try:
                        output_summary = chain.run(input_documents=docs)
                    except TypeError:
                        # fallback attempt
                        output_summary = chain.run(docs)

                    # Developer debug info
                    if st.session_state.get("dev_mode", False):
                        try:
                            first_len = len(docs[0].page_content) if docs else 0
                        except Exception:
                            first_len = -1
                        st.info(f"Docs loaded: {len(docs)}; first doc chars: {first_len}")
                        st.code("Prompt template used:\n" + prompt.template)

                st.success("Summary generated")
                st.subheader("Summary")
                st.write(output_summary)

                # Download button — provide text file
                b = BytesIO()
                b.write(output_summary.encode("utf-8"))
                b.seek(0)
                st.download_button(
                    label="Download summary (txt)",
                    data=b,
                    file_name="summary.txt",
                    mime="text/plain",
                )

        except Exception as e:
            # Show nicer error and full traceback in dev mode
            st.error(f"Exception while processing: {e}")
            if st.session_state.get("dev_mode", False):
                st.exception(traceback.format_exc())

# Footer / credits
st.markdown("---")
st.caption("Built with LangChain, Groq (ChatGroq), and Streamlit.")
