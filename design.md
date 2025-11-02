# Projekt

# Data index

Dane wejściowe mogą zostać wprowadzone w postaci plików PDF lub TXT/markdown

Procesy:
- budowa indexu z danych przygotowanych wstępnie przez klienta
- dodanie danych do istniejącego indexu



## PDF do markdown

Konwertowanie PDF'ów do dokumnetów markdown zachodzić może na dwa sposoby:
- zastosowanie pakietu `PyPDF2` - pakiet nie radzi sobie z polskimi znakami oraz tabelami [ **ODRZUCONE** ]
- zastosowanie pakietu `PyMuPDF` oraz pakietu `camelot` - połączenie tych dwóch rozwiązań pozwala na w miarę sensowne konwertowanie PDF'ów do markdownów z zachowaniem jako takiej struktury [ **ZAIMPLEMENTOWANE** ]
- zastosowanie modelu językowego (datalab-to/marker)[https://replicate.com/datalab-to/marker]

Z modelami może być tylko taki problem, że niektóre mogą niewspierać języka polskiego.

```mermaid
flowchart TD
    PDF-->PDFExtractor
    PDFExtractor-->Markdown
    Markdown-->LLM
    LLM-->Sections
```

## Podział na funkcjonalne sekcje

Tekst pozyskany z PDF'a lub pliku TXT przechodzi następnie przez fazę podziału na sekcje, 
które będą zawierały spójne informacje np. skład, dawkowanie, przechowywanie, etc.

Model automatycznie podzieli dokument na sekcje z których będzie w stanie wyciągnąć informacje.

Output:
```
{
    "drug_name": ...,
    "section_name": ...,
    "section_content": ...
}
```

## Embeding sekcji

`section_name: section_content`

## Zapis w bazie danych:

- drug_name
- section_name
- section_content
- embeding - LLM

# Koncept

```mermaid
flowchart TD
    PDF(["CHPL - PDF"])-->Markdown
    Markdown-->SplitSections
    SplitSections-->OpenRouter
    SplitSections-->Sections(["Sections"])
    SplitSections-->Gemini25[["google/gemini-2.5-flash"]]
    Sections-->ChromaDB
    ChromaDB-->OpenAIEmbed[["openai/text-embedding-3-large"]]
    Query-->ChromaDB
    ChromaDB-->Results
    ChromaDB-->OpenRouter
    Results(["Raw results"])-->ValidationFilter
    ValidationFilter-->OpenRouter
    ValidationFilter-->FinalResult(["Results"])
```
