# SENSE — Smart Resume Analyzer and Summarizer

SENSE analyzes PDF, DOCX, and TXT resumes, extracts skills and resume sections, calculates readiness and job-description match indicators, and generates a recruiter-focused candidate profile. It also includes a small FAQ portal assistant.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

- Repository: `NikkeBest/SENSE`
- Branch: `main`
- Main file path: `app.py`

The repository includes the parser in `modules/parser.py`, the summarizer in `summarizer.py`, the FAQ assistant in `chatbot.py`, and starter skill profiles in `config/skills/`.

## Summarization note

The summarizer attempts to use the configured Ollama model when an Ollama service is reachable. A hosted Streamlit instance does not automatically include a local Ollama server; when it cannot reach Ollama, the summarizer uses its built-in extractive fallback. The fallback selects information from the resume text rather than inventing details.

Uploaded resume files are written to a temporary file for parsing and removed after processing. The app does not intentionally save resumes to a database.
