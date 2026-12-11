"""Streamlit chat UI for the TN Government schemes RAG chatbot.

Run:  streamlit run app.py
"""

import openai
import streamlit as st

from rag import SchemeRAG

st.set_page_config(page_title="TN Schemes Assistant", page_icon="🌾", layout="centered")


@st.cache_resource
def load_rag() -> SchemeRAG:
    return SchemeRAG()


st.title("🌾 TN Agriculture Schemes Assistant")
st.caption(
    "Ask about Tamil Nadu Government schemes listed under the Agriculture - Farmers Welfare "
    "Department on [tn.gov.in](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==). "
    "Answers are grounded in the scraped scheme pages and cite their sources."
)

try:
    rag = load_rag()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Schemes to retrieve (top-k)", 2, 12, 6)
    st.write(f"Indexed schemes: **{len(rag.schemes)}**")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.subheader("Try asking")
    examples = [
        "Which schemes distribute seeds?",
        "How do I apply for farmer training?",
        "What subsidies exist for micro and small enterprises?",
        "Tell me about the UYEGP scheme",
        "Is there any scheme for women farmers?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(hits: list[dict]) -> None:
    if not hits:
        return
    with st.expander(f"Sources ({len(hits)})"):
        for h in hits:
            st.markdown(f"**[{h['id']}]** [{h['title']}]({h['url']}) · score {h['score']}")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources", []))

question = st.chat_input("Ask about a scheme…") or st.session_state.pop("pending", None)

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer, hits = "", []
        try:
            for kind, payload in rag.answer_stream(question, history, k=top_k):
                if kind == "sources":
                    hits = payload
                else:
                    answer += payload
                    placeholder.markdown(answer + "▌")
        except openai.AuthenticationError:
            answer = "⚠️ Invalid `OPENAI_API_KEY`. Check the key in your `.env` file."
        except openai.RateLimitError:
            answer = "⚠️ Rate limited or out of quota on the OpenAI API. Please wait or check billing."
        except openai.APIConnectionError:
            answer = "⚠️ Could not reach the OpenAI API. Check your internet connection."
        except openai.APIStatusError as e:
            answer = f"⚠️ API error ({e.status_code}): {e.message}"
        placeholder.markdown(answer)
        show_sources(hits)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": hits})
