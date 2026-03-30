# Gemini Streamlit Chatbot

A standalone regular-chat Streamlit app extracted from the RAG project.

## Features

- Plain Gemini chat without document retrieval
- Sidebar model selection
- Automatic fallback across configured Gemini models
- Optional Gemini 2.5 Google Search grounding
- System prompt editing
- Simple diagnostics for API key visibility and model failover

## Setup

```powershell
cd C:\Users\tiger\project\gemini-streamlit-chatbot
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` or your shell.

Optional grounding settings:

```text
GEMINI_ENABLE_SEARCH_GROUNDING=false
GEMINI_SEARCH_GROUNDING_MODEL=gemini-2.5-flash
GEMINI_SEARCH_GROUNDING_MODELS=gemini-2.5-flash,gemini-2.5-flash-lite
```

## Run

```powershell
cd C:\Users\tiger\project\gemini-streamlit-chatbot
streamlit run app.py
```

## Model configuration

The app uses these display labels by default:

- `Gemini 3.1 Flash Lite`
- `Gemini 3 Flash`
- `Gemini 2.5 Flash`
- `Gemini 2.5 Flash Lite`

Mapped API ids:

- `Gemini 3.1 Flash Lite` -> `gemini-3.1-flash-lite-preview`
- `Gemini 3 Flash` -> `gemini-3-flash-preview`
- `Gemini 2.5 Flash` -> `gemini-2.5-flash`
- `Gemini 2.5 Flash Lite` -> `gemini-2.5-flash-lite`

When Search grounding is enabled, the app uses the direct `google-genai` SDK with a separate Gemini 2.5 grounding model and shows the returned search queries and cited URLs in the UI.

## How Search Grounding Works

When `Enable Google Search grounding` is turned on in the sidebar, the app switches from the normal LangChain chat path to a grounded Gemini path for that request.

Request flow:

1. The app reads the selected grounding model from the sidebar.
2. It builds a grounded prompt from the chat history and the current user question.
3. It calls the direct `google-genai` SDK instead of `ChatGoogleGenerativeAI`.
4. The Gemini request enables the `google_search` tool.
5. Gemini can use Google Search during answer generation.
6. The app extracts returned grounding metadata, including:
   - search queries
   - cited web sources
   - source domains and URLs
7. The UI shows the grounded answer plus the queries and source links in the `Last model run` panel.

Behavior notes:

- When grounding is off, the app uses the normal LangChain chat flow and LLM fallback chain.
- When grounding is on, the app uses the direct `google-genai` grounded path.
- The grounding path now has its own grounding-model fallback chain, separate from the normal chat-model fallback chain.

## Tests

```powershell
cd C:\Users\tiger\project\gemini-streamlit-chatbot
C:\Users\tiger\project\.venv\Scripts\python.exe -m pytest tests\test_app.py
```
