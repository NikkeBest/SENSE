"""Portal Assistant Chatbot using TF-IDF + Cosine Similarity."""
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STARTER_QUESTIONS: List[str] = [
    "What file formats are supported?",
    "How does this project work?",
    "Where can I upload my resume?",
]

TAB_LABELS: Dict[str, str] = {
    "analyzer": "Resume Analyzer and Summarizer",
    "about": "Project Info / About",
    "chatbot": "Portal Assistant (Chatbot)",
}

FAQ_KB: List[Dict[str, object]] = [
    {
        "intent": "file_formats",
        "questions": [
            "What file formats are supported?",
            "Can I upload a PDF, DOCX, or TXT file?",
            "What is the maximum file size limit?",
            "Which resume file types work?",
        ],
        "answer": (
            "SENSE accepts **PDF, DOCX, and TXT** files up to **10 MB**. "
            "You can also paste raw resume text directly if you prefer not to upload a file."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "upload_location",
        "questions": [
            "Where can I upload my resume?",
            "How do I summarize or analyze a resume?",
            "Where do I paste my job description?",
            "Take me to the resume analyzer tab.",
        ],
        "answer": (
            "Open the **Resume Analyzer and Summarizer** tab, upload your file (or paste text) "
            "on the left panel, choose a Target Role Profile, optionally paste a Job Description "
            "or custom skills, then click **Analyze and Summarize**."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "how_it_works",
        "questions": [
            "How does this project work?",
            "What is the NLP pipeline?",
            "How does the summarizer work?",
            "Which model generates the summary?",
        ],
        "answer": (
            "SENSE runs a 4-stage pipeline: (1) **Document Ingestion & Cleaning** via PyMuPDF/python-docx, "
            "(2) **Section Segmentation & Skill Matching** with regex and role skill profiles, "
            "(3) **Local Summarization** using Ollama (`llama3.2:3b`) to produce Contact Info, "
            "Candidate Highlights, and Recruiter Judgement, and (4) this **TF-IDF Portal Assistant**."
        ),
        "target_tab": "about",
    },
    {
        "intent": "scoring",
        "questions": [
            "How is the readiness score calculated?",
            "How does job match percentage work?",
            "What affects my resume score?",
            "How is JD analysis computed?",
        ],
        "answer": (
            "Your **Readiness Score (0-100)** combines: core sections present (up to **30 pts**), "
            "detected skills (up to **25 pts**), strong action verbs (up to **12 pts**), "
            "quantified metrics (up to **13 pts**), and JD skill match (up to **20 pts**; "
            "defaults to **10 pts** if no Job Description is provided)."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "privacy",
        "questions": [
            "Is my resume stored or shared?",
            "Is my data private and safe?",
            "Does this upload my CV to OpenAI or the cloud?",
        ],
        "answer": (
            "Your resume is processed **locally** on the host machine. "
            "Summarization uses a local **Ollama (`llama3.2:3b`)** model rather than an external cloud API, "
            "and your file is not permanently saved to a remote database."
        ),
        "target_tab": None,
    },
    {
        "intent": "scanned_pdf",
        "questions": [
            "What if my PDF doesn't extract properly?",
            "Why is my resume text empty or showing a warning?",
            "Does it support scanned image PDFs?",
            "My multi-column PDF looks messy.",
        ],
        "answer": (
            "SENSE reads selectable text only—scanned or image-based PDFs trigger a warning because "
            "there is no embedded text layer. Convert the CV to a text-based PDF/DOCX or copy-paste "
            "the text into **Or Paste Resume Text** on the Analyzer tab."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "summary_options",
        "questions": [
            "What is the difference between Short and Detailed summary?",
            "What do General and Role-Tailored mean?",
            "How do summary length and focus settings work?",
        ],
        "answer": (
            "**Summary Length** (`Short` vs. `Detailed`) and **Summary Focus** "
            "(`General` vs. `Role-Tailored`) are UI options passed into the pipeline. "
            "Pasting a target **Job Description** unlocks role-specific fit comparisons inside "
            "the **Recruiter Judgement** section."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "custom_skills",
        "questions": [
            "Can I add custom required skills?",
            "What is Target Role Profile?",
            "How do I check specific company requirements?",
        ],
        "answer": (
            "Yes. On the **Resume Analyzer and Summarizer** tab, pick a **Target Role Profile** "
            "(loaded from `config/skills/`) and list extra skills—one per line—under "
            "**Custom Required Skills** to include them in JD matching."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "download_report",
        "questions": [
            "Can I download the summary and feedback?",
            "How do I export my report?",
            "Where is the Download Full Report button?",
        ],
        "answer": (
            "After clicking **Analyze and Summarize**, scroll to the bottom of the right-hand "
            "panel on the **Resume Analyzer and Summarizer** tab to download your report as a `.txt` file."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "about_team",
        "questions": [
            "Who built this project?",
            "What is the commercial use case?",
            "Who is SENSE made for?",
            "Tell me about the project team.",
        ],
        "answer": (
            "**SENSE** was developed by Team SENSE (Soon, Eugene, Nurin, and Soong) for **BAXI 3413 NLP** "
            "at UTeM. It targets **university students/job seekers** checking CV readiness, "
            "**recruiters/HR teams** speeding up screening, and **career centers** giving consistent feedback."
        ),
        "target_tab": "about",
    },
]

_CORPUS: List[str] = []
_CORPUS_INDEX: List[int] = []
for idx, entry in enumerate(FAQ_KB):
    for q in entry["questions"]:
        _CORPUS.append(str(q))
        _CORPUS_INDEX.append(idx)

_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
_MATRIX = _VECTORIZER.fit_transform(_CORPUS)

def answer_question(user_message: str, threshold: float = 0.18) -> Tuple[str, Optional[str], float]:
    """Return (reply_text, target_tab_id, confidence_score)."""
    query = (user_message or "").strip()
    if not query:
        return "Ask me anything about SENSE, supported files, scoring, or where to find features.", None, 0.0

    if query.lower().rstrip("!. ") in {"hi", "hello", "hey", "good morning", "good afternoon"}:
        return (
            "Hi! I'm the SENSE Portal Assistant. Try asking: *\"What file formats are supported?\"*, "
            "*\"How does this project work?\"*, or *\"Where can I upload my resume?\"*",
            None,
            1.0,
        )

    vec = _VECTORIZER.transform([query])
    sims = cosine_similarity(vec, _MATRIX).flatten()
    best_pos = int(sims.argmax())
    best_score = float(sims[best_pos])

    if best_score < threshold:
        return (
            "I'm not sure about that one yet. You can ask about **supported file formats**, "
            "**how the NLP pipeline and scoring work**, **privacy**, **scanned PDFs**, "
            "or **where to upload a resume**.",
            None,
            best_score,
        )

    entry = FAQ_KB[_CORPUS_INDEX[best_pos]]
    reply = str(entry["answer"])
    target_tab = entry["target_tab"]
    if isinstance(target_tab, str):
        reply += f"\n\n*Tip: Use the button below to jump straight to **{TAB_LABELS[target_tab]}**.*"
    return reply, target_tab if isinstance(target_tab, str) else None, round(best_score, 3)
