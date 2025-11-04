import streamlit as st
import base64
import os


st.set_page_config(
    page_title="DrugsSearcher", 
    page_icon="drugsearcher_logo.png",
    layout="wide"
)

with open("drugsearcher_logo.png", "rb") as f:
    data = f.read()

encoded = base64.b64encode(data).decode()

@st.dialog("AI Act")
def ai_act():
    st.write("Ostrzeżenie...")

    if st.button("Rozumiem"):
        st.session_state.dialog_shown = True
        st.rerun()


# Sprawdzenie, czy dialog już był pokazany
if "dialog_shown" not in st.session_state:
    st.session_state.dialog_shown = False

# Pokazanie dialogu tylko raz
if not st.session_state.dialog_shown:
    ai_act()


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

tab_search, tab_data, tab_upload, tab_config = st.tabs(
    [
        "Szukaj",
        "Zobacz dane źródłowe",
        "Załaduj pliki",
        "Konfiguracja"
    ]
)




with tab_search:
    st.markdown(
        "Zadaj pytanie dotyczące **Charakterystyki Produktu Leczniczego..**."
    )
    st.markdown("Ostrzeżenie...")
    query = st.text_input("Pytanie:", key ="query_input")

    if st.button("Zapytaj..."):
        if query:
            with st.spinner(""):
                answer = "Jeszcze nie ma..."
                st.divider()
                st.subheader("Odpowiedź:")
                st.markdown(answer)
    
                with st.expander("Kontekst"):
                    st.write(f"Kontekst...")
                with st.expander("Koszty..."):
                    st.write("Koszt zapytania")
        else:
            st.warning("Pytanie wpisać proszę :)")

with tab_data:
    st.markdown("Dane żródłowe...")
    try:
        for file in os.listdir("/app/data"):
            st.markdown(f"- {file}")
    except:
        st.markdown("Pliki źródłowe tymczasowo niedostępne...")

with tab_upload:
    st.markdown("Załaduj pliki")
    uploaded_files = st.file_uploader("Załaduj pliki", accept_multiple_files=True, type = ("txt", "pdf"))
    for uploaded_file in uploaded_files:
        # TODO save files to data drirectory
        # index files
        pass
    if st.button("Index..."):
        pass

with tab_config:
    st.markdown("Skonfiguruj")
    openrouter_key=st.text_input("OpenRouter key:", type="password")

