
import streamlit as st
import base64
import os
from file_helper import extract_paragraph, display_pdf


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
    AI_act_chunk = '''
    **Ostrzeżenie dotyczące korzystania z aplikacji**\n
    To narzędzie wykorzystuje sztuczną inteligencję do wyszukiwania informacji w kartach charakterystyki produktów leczniczych i ma wyłącznie charakter informacyjny.\n
    Ważne ograniczenia:

    - Aplikacja **nie może** być używana do diagnozy medycznej ani zastępować konsultacji z lekarzem lub farmaceutą
    - System może generować **niepełne lub błędne** informacje
    - Informacje mogą być **nieaktualne lub niezgodne** z najnowszymi danymi
    - Nie należy podejmować decyzji dotyczących leczenia wyłącznie na podstawie wyników z tej aplikacji\n

    Przed zastosowaniem jakichkolwiek informacji dotyczących leków zawsze skonsultuj się z lekarzem lub farmaceutą.\n
    Podstawa prawna: https://artificialintelligenceact.eu/the-act/
    '''
    st.write(AI_act_chunk)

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
    st.markdown(":red[**UWAGA**]: To narzędzie ma charakter wyłącznie informacyjny i nie zastępuje konsultacji z lekarzem lub farmaceutą. System AI może popełniać błędy.")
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
    st.markdown("Dane żródłowe:")
    # TODO zmigrować do konfigu!!!
    data_path = os.path.join("/", "app", "data")
    try:
        file_list = os.listdir(data_path)
        # TODO: redesign it cannot re-parse all files every time!!!
        # Example: - parse only once and store results in sqlite or json!!!
        # files_dict = {extract_paragraph(os.path.join(data_path, item)): item for item in file_list}
        files_dict = {item: item for item in file_list}
        option = st.selectbox(
            "Wybierz plik:",
            files_dict.keys(),
            index = None
        )
        if option is not None:  
            pdf_url = os.path.join(data_path, files_dict[option])
            display_pdf(pdf_url)
            with open(pdf_url, "rb") as f:
                st.download_button("Pobierz PDF", f.read(), file_name=files_dict[option])

    except Exception as e:
        st.error(f"Błąd: {e}")
    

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

