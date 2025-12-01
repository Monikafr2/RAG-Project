import streamlit as st
import base64
import os
import sys
import asyncio
import chromadb
from chromadb.config import Settings

# Add the drugs package to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../code/drugs/src')))
from drugs import question_answer_module, chromadbrouter

st.set_page_config(
    page_title="DrugsSearcher", 
    page_icon="drugsearcher_logo.png",
    layout="wide"
)

# ----------------------------
# Force the correct chroma_store path
# ----------------------------
CORRECT_CHROMA_PATH = os.path.join(os.path.dirname(__file__), "../code/drugs/src/chroma_store")
st.session_state.chroma_path = os.path.abspath(CORRECT_CHROMA_PATH)
os.environ["CHROMA_PERSIST_PATH"] = st.session_state.chroma_path

# ----------------------------
# Load logo
# ----------------------------
try:
    with open("drugsearcher_logo.png", "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
except FileNotFoundError:
    encoded = None
    st.warning("Logo file not found")

# ----------------------------
# AI Act dialog
# ----------------------------
@st.dialog("AI Act")
def ai_act():
    AI_act_chunk = '''
    **Ostrzeżenie dotyczące korzystania z aplikacji**\n
    To narzędzie wykorzystuje sztuczną inteligencję do wyszukiwania informacji w wybranych artykułach naukowych ma wyłącznie charakter informacyjny.\n
    Ważne ograniczenia: 

    - System może generować **niepełne lub błędne** informacje
    - Informacje mogą być **nieaktualne lub niezgodne** z najnowszymi danymi\n

    Podstawa prawna: https://artificialintelligenceact.eu/the-act/
    '''
    st.write(AI_act_chunk)

    if st.button("Rozumiem"):
        st.session_state.dialog_shown = True
        st.rerun()

# ----------------------------
# Session state initialization
# ----------------------------
if "dialog_shown" not in st.session_state:
    st.session_state.dialog_shown = False

if "openrouter_key" not in st.session_state:
    st.session_state.openrouter_key = os.getenv("OPENROUTER_API_KEY", "")

if "collection_name" not in st.session_state:
    st.session_state.collection_name = "scientific_articles_split_without_references"

if "n_results" not in st.session_state:
    st.session_state.n_results = 5

if "distance_threshold" not in st.session_state:
    st.session_state.distance_threshold = 1.5

if "query_count" not in st.session_state:
    st.session_state.query_count = 0

# Show dialog only once
if not st.session_state.dialog_shown:
    ai_act()

# ----------------------------
# Display logo
# ----------------------------
if encoded:
    _, col2, _ = st.columns(3)
    with col2:
        st.markdown(
            f"""
            <div style="display: flex; justify-content: center; align-items: center;">
                <img src="data:image/png;base64,{encoded}" style="max-width:30%; height:auto;">
            </div>
            """,
            unsafe_allow_html=True
        )

# ----------------------------
# Tabs
# ----------------------------
tab_search, tab_config, tab_debug = st.tabs(
    ["🔍 Szukaj", "⚙️ Konfiguracja", "🐛 Debug"]
)

# ----------------------------
# SEARCH TAB
# ----------------------------
with tab_search:
    st.markdown("Zadaj pytanie dotyczące **Najnowszych zastosowań ML i AI w farmacji**.")
    st.markdown(":red[**UWAGA**]: To narzędzie ma charakter wyłącznie informacyjny. System AI może popełniać błędy.")
    
    query = st.text_input("Pytanie:", key="query_input", placeholder="np. What disease is DiSyn designed for?")
    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("🔍 Zapytaj", type="primary", use_container_width=True)
    with col2:
        show_context = st.checkbox("Pokaż pełny kontekst", value=False)

    option = st.selectbox(
        "Wybierz bazę kontekstową:",
        ["Na bazie GROBID", "Na bazie Gemini 3"]
    )
    
    collections = {
        "Na bazie GROBID": "scientific_articles_split_without_references",
        "Na bazie Gemini 3": "scientific_articles_gemini3"
    }
    
    if ask_button and query:
        if not st.session_state.openrouter_key:
            st.error("⚠️ Proszę ustawić klucz OpenRouter API w zakładce 'Konfiguracja'")
        else:
            os.environ["OPENROUTER_API_KEY"] = st.session_state.openrouter_key
            st.session_state.query_count += 1
            
            with st.spinner("🔄 Szukam odpowiedzi..."):
                try:
                    result = asyncio.run(
                        question_answer_module.answer_and_validate(
                            question=query,
                            collection_name=collections[option],
                            show_context=False, 
                            persist_directory=st.session_state.chroma_path
                        )
                    )

                    if not result or not result[0]:
                        st.warning("⚠️ Nie znaleziono odpowiedzi w bazie danych.")
                        st.info("Sprawdź zakładkę 'Debug' aby zdiagnozować problem.")
                    else:
                        answer, is_valid, cost, context = result
                        st.divider()
                        col_answer, col_valid = st.columns([5, 1])
                        with col_answer:
                            st.subheader("📝 Odpowiedź:")
                            st.markdown(
                            f"""<div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; border-left: 5px solid {'#28a745' if is_valid else '#dc3545'};">{answer}</div>""",
                            unsafe_allow_html=True
                        )
                        with col_valid:
                            if is_valid:
                                st.success("✅ Zwalidowana")
                            else:
                                st.error("❌ Niezwalidowana")

                        if show_context:
                            with st.expander("📄 Kontekst użyty do odpowiedzi", expanded=True):
                                st.text(context)
                        with st.expander("💰 Informacje o kosztach"):
                            st.metric("Koszt zapytania", f"${cost:.5f}")
                            st.caption(f"Kolekcja: {option}")
                            st.caption(f"Wynik: Top {st.session_state.n_results} wyników")
                except Exception as e:
                    st.error(f"❌ Błąd podczas przetwarzania zapytania: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    elif ask_button:
        st.warning("⚠️ Proszę wpisać pytanie")

# ----------------------------
# CONFIGURATION TAB
# ----------------------------
with tab_config:
    st.markdown("### ⚙️ Konfiguracja systemu")
    st.markdown("#### 🔑 Klucz API")
    openrouter_key = st.text_input(
        "OpenRouter API Key:", type="password", value=st.session_state.openrouter_key,
        help="Wprowadź swój klucz API z OpenRouter (https://openrouter.ai/keys)"
    )
    if st.button("💾 Zapisz klucz API"):
        st.session_state.openrouter_key = openrouter_key
        st.success("✅ Klucz API został zapisany")
        st.rerun()
    
    st.divider()
    st.markdown(f"#### 📁 Ścieżka do ChromaDB\n{st.session_state.chroma_path}")
    if os.path.exists(st.session_state.chroma_path):
        st.success(f"✅ Ścieżka istnieje")
    else:
        st.error(f"❌ Ścieżka nie istnieje: {st.session_state.chroma_path}")

# ----------------------------
# DEBUG TAB
# ----------------------------
with tab_debug:
    st.markdown("### 🐛 Narzędzia diagnostyczne")
    
    if st.button("🧪 Testuj połączenie", key="test_connection"):
        if not st.session_state.openrouter_key:
            st.error("⚠️ Najpierw ustaw klucz API w zakładce 'Konfiguracja'")
        else:
            os.environ["OPENROUTER_API_KEY"] = st.session_state.openrouter_key
            os.environ["CHROMA_PERSIST_PATH"] = st.session_state.chroma_path
            with st.spinner("Testowanie..."):
                try:
                    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
                        collection_name=st.session_state.collection_name,
                        persist_directory=st.session_state.chroma_path
                    )
                    st.success("✅ Połączenie z ChromaDB działa")
                    st.info(f"📊 Kolekcja '{st.session_state.collection_name}' zawiera **{embedder.collection.count()}** dokumentów")
                except Exception as e:
                    st.error(f"❌ Błąd połączenia: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
