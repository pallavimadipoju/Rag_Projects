# Ask About Me: Naive RAG Chatbot

A question-answering API over a profile document, with an automated evaluation of answer quality.
The profile is **demo data** for a fictional person.

## Architecture

```mermaid
flowchart TD
    subgraph Index["Indexing (at startup)"]
        A[profile.txt] --> B[Split by paragraph] --> C[Embed with all-MiniLM-L6-v2] --> D[(Vectors in memory)]
    end
    subgraph Query["Query (per request)"]
        Q[User question] --> API[FastAPI /ask] --> E[Embed question]
        E --> S[Cosine similarity, top 2]
        D --> S
        S --> P[Prompt: context + question] --> L[Groq LLM] --> R[Answer + sources]
        R --> X[(Excel log)]
    end
    subgraph Eval["Evaluation (testing.py)"]
        G[Golden dataset] --> M[DeepEval: relevancy, faithfulness, contextual recall]
    end
```

## Tech stack
Python, FastAPI, sentence-transformers, NumPy, Groq (`openai/gpt-oss-20b`), DeepEval, openpyxl

## Setup (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set GROQ_API_KEY=your-key
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs

## Evaluation
Run `python testing.py`. Results are saved to `test_results.xlsx`.

## Known limitations
- Some questions retrieve the wrong paragraphs (for example "Where does Arjun work?")
- Only 2 chunks are retrieved, so "list all projects" cannot be fully answered
- No chat memory or authentication

## Next: Advanced RAG
Hybrid search, reranking and query rewriting, compared on the same golden dataset.