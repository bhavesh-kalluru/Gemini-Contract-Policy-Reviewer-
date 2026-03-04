# Gemini Contract & Policy Reviewer (Streamlit + Gemini)

A modern, dark-themed **Streamlit** app powered by **Google Gemini** that helps you review contracts, policies, and PDFs. Upload a document and:
- Ask questions grounded in the PDF (RAG-style retrieval)
- Get risk flags (red/yellow/green) with explanations
- Rewrite clauses in safer / clearer language
- Export a clean Markdown report

> ⚠️ Note: This project is for informational purposes only and is **not legal advice**.

---

## Demo Features

✅ **Upload & Index**
- Upload a PDF and extract text
- Chunk the content for fast retrieval

✅ **Ask the Document (RAG Q&A)**
- Ask questions like:  
  - “What are the termination conditions?”  
  - “Is there auto-renewal?”  
  - “Summarize payment terms.”

✅ **Risk Flags**
- Detect risky clauses (liability, indemnity, arbitration, auto-renewal, data sharing, etc.)
- Get rationale + safer suggestions

✅ **Rewrite Clause**
- Rewrite selected clauses in clearer/safer language
- Keeps tone professional and readable

✅ **Export**
- Generate a Markdown review report for sharing

---

## Tech Stack

- **Streamlit** (UI)
- **Google Gemini API** (LLM)
- **PyPDF** (PDF text extraction)
- **Local retrieval (TF-IDF)** for fast RAG-style grounding
- **dotenv** for secure API key loading

---

## Project Structure

```text
gemini_contract_reviewer/
├── app.py
├── requirements.txt
├── .env.example
├── .streamlit/
│   └── config.toml
└── src/
    ├── __init__.py
    ├── gemini_client.py
    ├── pdf_utils.py
    ├── rag.py
    ├── prompts.py
    └── reporting.py
Setup
1) Clone & create venv
git clone <your-repo-url>
cd gemini_contract_reviewer

python -m venv .venv
# mac/linux:
source .venv/bin/activate
# windows:
# .venv\Scripts\activate
2) Install dependencies
pip install -r requirements.txt
3) Add your Gemini API key

Create .env from the example:

cp .env.example .env

Edit .env:

GEMINI_API_KEY=your_api_key_here
4) Run the app
streamlit run app.py
Usage

Go to Upload & Index

Upload a PDF (contract, policy, offer letter, lease, etc.)

Use:

Ask the Document → Q&A grounded in your PDF

Risk Flags → detect risky clauses and recommended changes

Rewrite Clause → rewrite selected clause

Export → generate Markdown report

Troubleshooting
PDF text is empty

Some PDFs are scanned images (no selectable text).
In that case, you’ll need OCR (future enhancement).

Gemini 503 (high demand)

The API can temporarily return 503 due to high demand.
Retry, or switch to a faster model like gemini-1.5-flash.

“None” response in UI

If Gemini returns empty output, ensure your call wrapper returns "" instead of None, and add retries/timeouts.

Roadmap (optional improvements)

OCR fallback for scanned PDFs (Tesseract)

Better retrieval (embeddings + vector DB)

Multi-document comparison mode

PDF export report

Authentication + user sessions for deployed app

Disclaimer

This tool helps summarize and highlight potential risks but does not replace professional legal review.