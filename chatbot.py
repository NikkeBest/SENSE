"""Portal Assistant Chatbot using Word + Char-Ngram TF-IDF and Cosine Similarity."""

import re
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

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

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "hi", "hello", "hey", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "please", "should", "tell", "that", "the", "this",
    "to", "was", "what", "where", "which", "who", "will", "with", "would", "you",
    "your",
}

FOLLOW_UP_PHRASES = {"more", "else", "anything else", "continue", "next", "so", "then"}

FAQ_KB: List[Dict[str, object]] = [
    {
        "intent": "file_formats",
        "questions": [
            "What file formats are supported?",
            "What file format do you support?",
            "What file types are supported?",
            "Which resume file types work?",
            "Can I upload a PDF, DOCX, or TXT file?",
            "Can I upload an Excel file?",
            "Can I upload a JPG or PNG image?",
            "Does SENSE support Excel files?",
            "What is the maximum file size limit?",
        ],
        "answer": (
            "SENSE accepts only **PDF, DOCX, and TXT** files up to **10 MB**. "
            "You can also paste raw resume text directly if you prefer not to upload a file."
        ),
        "target_tab": "analyzer",
    },
    {
        "intent": "upload_location",
        "questions": [
            "Where can I upload my resume?",
            "How do I upload a file?",
            "How do I summarize or analyze a resume?",
            "Where can I see the analysis results?",
            "How do I view my resume analysis?",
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
            "Does SENSE use ChatGPT?",
            "Does SENSE use Ollama?",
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
            "Can the tool compare my resume with a job ad?",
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
            "Can it read scanned or image-based PDFs?",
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
            "Who is the target user?",
            "Who is this project designed for?",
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


def _normalize_text(text: str) -> str:
    """Lowercase, drop apostrophes/punctuation, and strip stopwords."""
    cleaned = (text or "").lower().replace("'", "")
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    return " ".join(t for t in tokens if t not in STOP_WORDS)


_CORPUS: List[str] = []
_CORPUS_INDEX: List[int] = []
for idx, entry in enumerate(FAQ_KB):
    for q in entry["questions"]:  # type: ignore[index]
        _CORPUS.append(_normalize_text(str(q)))
        _CORPUS_INDEX.append(idx)

_VECTORIZER = FeatureUnion(
    transformer_list=[
        ("word", TfidfVectorizer(ngram_range=(1, 2))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ],
    transformer_weights={"word": 0.6, "char": 0.4},
)
_MATRIX = _VECTORIZER.fit_transform(_CORPUS)


def _match_text(text: str) -> Tuple[Optional[int], float]:
    norm = _normalize_text(text)
    if not norm:
        return None, 0.0
    vec = _VECTORIZER.transform([norm])
    sims = cosine_similarity(vec, _MATRIX).flatten()
    best_pos = int(sims.argmax())
    return _CORPUS_INDEX[best_pos], float(sims[best_pos])


def answer_question(user_message: str, threshold: float = 0.25) -> Tuple[str, Optional[str], float]:
    """Return (reply_text, target_tab_id, confidence_score)."""
    query = (user_message or "").strip()
    if not query:
        return "Ask me anything about SENSE, supported files, scoring, or where to find features.", None, 0.0

    low_clean = re.sub(r"[^\w\s]", "", query.lower()).strip()
    if low_clean in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
        return (
            "Hi! I'm the SENSE Portal Assistant. Try asking: *\"What file formats are supported?\"*, "
            "*\"How does this project work?\"*, or *\"Where can I upload my resume?\"*",
            None,
            1.0,
        )

    norm_full = _normalize_text(query)
    if not norm_full or norm_full in FOLLOW_UP_PHRASES:
        return (
            "I handle one complete question at a time (I don't keep memory of earlier messages yet). "
            "Try asking a full question—for example, *\"How is the readiness score calculated?\"* "
            "or *\"Where can I upload my resume?\"*",
            None,
            0.0,
        )

    raw_clauses = [
        c.strip()
        for c in re.split(r"\b(?:and|also)\b|[?;]+", query, flags=re.IGNORECASE)
        if c.strip()
    ]
    matched: List[Tuple[int, float]] = []
    seen_intents = set()

    if len(raw_clauses) > 1:
        for clause in raw_clauses:
            idx, score = _match_text(clause)
            if idx is not None and score >= 0.30 and idx not in seen_intents:
                seen_intents.add(idx)
                matched.append((idx, score))

    if not matched:
        idx, score = _match_text(query)
        if idx is not None and score >= threshold:
            matched.append((idx, score))
        else:
            return (
                "I'm not sure about that one yet. You can ask about **supported file formats**, "
                "**how the NLP pipeline and scoring work**, **privacy**, **scanned PDFs**, "
                "or **where to upload a resume**.",
                None,
                round(score, 3),
            )

    matched = matched[:2]
    reply = "\n\n".join(str(FAQ_KB[idx]["answer"]) for idx, _ in matched)

    target_tab: Optional[str] = None
    for idx, _ in sorted(matched, key=lambda pair: pair[1], reverse=True):
        tab = FAQ_KB[idx]["target_tab"]
        if isinstance(tab, str):
            target_tab = tab
            break

    top_score = max(score for _, score in matched)
    return reply, target_tab, round(top_score, 3)