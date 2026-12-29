"""
Resume Summarizer & NLP Pipeline (Member 2) — Ollama version

Pipeline:
    Member 1 parser -> structured resume facts -> local Ollama model -> summary

Output:
    one recruiter-focused candidate profile with a short assessment,
    factual bullet-point highlights, and a cautious hiring recommendation.

Legacy summary_type arguments are accepted for integration compatibility.

Keeps the existing public functions:
    summarize_resume(...)
    parse_and_summarize_resume(...)
    extract_key_strengths(...)

Install/run:
    pip install ollama
    ollama pull llama3.2:3b
    ollama serve
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

try:
    import ollama
except ImportError:
    ollama = None


# Change this if you downloaded another Ollama model.
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_HOST = None 

PROFILE_PROMPT = """
You are a resume summarization assistant. Review the complete structured information
and resume text provided by the parser, then create a concise, recruiter-friendly
candidate profile based only on supported resume evidence.

Return exactly these sections:

**Contact Information**
Use point form. Include ONLY Full Name, Email, Phone, and LinkedIn when available.
Do not include Location, Portfolio, or Personal Website.

**Candidate Highlights**
Organize relevant information under these headings. Under each heading, use concise
bullet points that tell a recruiter what the candidate has, has done, or can demonstrate.
Do not write long paragraphs or copy the resume verbatim. Omit headings with no useful
supported information.

- **Education:** degree, institution, dates, CGPA, and only relevant coursework.
- **Skills:** useful technical and role-related skills, grouped clearly if helpful.
- **Experience:** relevant work, internship, or practical experience, if stated.
- **Projects:** project purpose, technologies, and the candidate's contribution or outcome.
- **Leadership & Achievements:** leadership roles, responsibilities, competitions, awards,
  and meaningful accomplishments.

Keep each bullet short and specific. Prioritize recruiter-relevant evidence, avoid
repetition, generic soft skills, low-value details, and unsupported claims. Do not infer
that the candidate lacks a skill just because it is not mentioned. Do not invent,
overstate, or contradict facts. Treat parser estimates or analysis as potentially
inaccurate; prefer explicit resume text and extracted evidence.

**Recruiter Judgement**
Write exactly ONE paragraph. If a job description is supplied, compare its requirements
with evidence from the resume, noting strengths and requirements not clearly evidenced.
If no job description is supplied, give a balanced general candidate impression and
state that role-specific fit cannot be assessed. Missing evidence does not mean the
candidate lacks a skill. Do not make a definitive hiring decision.

The final profile should be clear, concise, and easy for a recruiter to scan.
"""


def _clean_text(text: str) -> str:
    text = str(text or "").replace("\r", "\n")
    text = re.sub(r"[•▪●◦]", "- ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _get_resume_text(parser_result: Any) -> str:
    if isinstance(parser_result, str):
        return _clean_text(parser_result)

    if not isinstance(parser_result, dict):
        raise TypeError(
            "parser_result must be resume text or Member 1's result dictionary"
        )

    for key in ("cleaned_text", "raw_text", "resume_text", "text"):
        value = parser_result.get(key)
        if isinstance(value, str) and value.strip():
            return _clean_text(value)

    sections = parser_result.get("sections")
    if isinstance(sections, dict):
        chunks = []
        for heading, content in sections.items():
            body = content if isinstance(content, str) else "\n".join(
                map(str, content or [])
            )
            if body.strip():
                chunks.append(f"{heading}:\n{body}")
        if chunks:
            return "\n\n".join(chunks)

    raise ValueError("No resume text found in parser output.")


def _resume_context(parser_result: Any) -> str:
    """Prefer parser's sections and extracted facts, but always retain resume text."""
    resume_text = _get_resume_text(parser_result)

    if not isinstance(parser_result, dict):
        return resume_text

    pieces = []
    sections = parser_result.get("sections")
    if isinstance(sections, dict):
        for heading, content in sections.items():
            body = content if isinstance(content, str) else "\n".join(
                map(str, content or [])
            )
            if body.strip():
                pieces.append(f"[{heading}]\n{body}")

    info = parser_result.get("extracted_info")
    if isinstance(info, dict):
        facts = []
        for key, value in info.items():
            if value is None or value == "" or value == []:
                continue
            if isinstance(value, (list, tuple)):
                value = ", ".join(map(str, value))
            facts.append(f"{key}: {value}")
        if facts:
            pieces.append("[Parser-extracted facts]\n" + "\n".join(facts))

    # Resume text remains the source of truth; sections/facts give the model context.
    pieces.append("[Full resume text]\n" + resume_text)
    return "\n\n".join(pieces)


def _mode_name(summary_type: str) -> str:
    value = (summary_type or "general").strip().lower()
    aliases = {
        "general summary": "general",
        "30-second recruiter summary": "recruiter",
        "recruiter summary": "recruiter",
        "role-tailored": "tailored",
        "role tailored": "tailored",
        "tailored summary": "tailored",
    }
    value = aliases.get(value, value)
    if value not in SUMMARY_PROMPTS:
        return "general"
    return value


def _ollama_generate(prompt: str) -> str:
    if ollama is None:
        raise RuntimeError(
            "The 'ollama' Python package is missing. Install it with: pip install ollama"
        )

    client = ollama.Client(host=OLLAMA_HOST) if OLLAMA_HOST else ollama
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful resume summarization assistant. "
                    "Use only the supplied resume evidence. Never invent facts."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.2, "num_ctx": 8192},
    )

    if isinstance(response, dict):
        content = response.get("message", {}).get("content", "")
    else:
        content = getattr(getattr(response, "message", None), "content", "")
    return str(content or "").strip()



def _normalize_summary_output(text: str) -> str:
    """Normalize model output so escaped newlines and repeated bullets render correctly."""
    text = str(text or "").replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    text = re.sub(r"(?m)^\s*(?:[-•]\s*){2,}", "- ", text)
    return text.strip()


def _build_prompt(
    resume_context: str,
    summary_type: str,
    job_description: Optional[str],
    summary_length: str,
) -> str:
    jd = (job_description or "").strip()
    jd_text = jd if jd else "No job description or target role was provided."

    return f"""
TASK:
{PROFILE_PROMPT}

JOB DESCRIPTION / TARGET ROLE:
{jd_text}

RESUME INFORMATION FROM PARSER:
{resume_context}

ASSESSMENT RULES:
- First identify the role, core responsibilities, required qualifications, and preferred
  qualifications from the job description. If the JD is vague, assess only what it states.
- Compare each important requirement against specific evidence in the resume/parser output.
- Prioritize evidence directly relevant to the role; do not give equal weight to unrelated skills.
- Base the fit level on the overall match, not one keyword or one project alone.
- Use parser match/missing-skill analysis as supporting information, not unquestionable truth.
- A requirement not mentioned in the resume is "not evidenced" or "needs verification",
  not proof that the candidate lacks it.
- Do not mistake education duration or student project work for professional employment.
- If no JD/target role is supplied, state that a role-specific assessment cannot be made.
- Return exactly three sections: Contact Information, Candidate Highlights, and Recruiter Judgement.\n- Contact Information and Candidate Highlights must be exhaustive resume extraction, not a short selective summary.\n- Include all skills mentioned anywhere in the full resume; check the skills section, coursework, project descriptions, leadership, and experience for additional tools/technologies.\n- Include each project and role separately, retaining names, dates, organizations, technologies, responsibilities, and specifics when available.\n- Do not write unsupported claims such as inferred soft skills, missing ROS experience, or "none mentioned" unless the resume explicitly supports that wording.\n- Only Recruiter Judgement should be job-focused, and it must be exactly one paragraph.
"""

def _extractive_fallback(
    parser_result: Any,
    job_description: Optional[str],
    summary_type: str,
    summary_length: str,
) -> str:
    """Simple safe fallback if Ollama is unavailable; selected text is source-grounded."""
    text = _get_resume_text(parser_result)
    lines = [line.strip(" •-\t") for line in text.splitlines() if len(line.strip()) > 15]
    if not lines:
        return ""

    mode = _mode_name(summary_type)
    jd_terms = set(re.findall(r"[a-zA-Z0-9+#.-]{3,}", (job_description or "").lower()))

    def score(line: str) -> float:
        low = line.lower()
        value = 0.0
        if re.search(r"\b(bachelor|degree|diploma|master|university|college|cgpa|gpa)\b", low):
            value += 2 if mode == "general" or mode == "recruiter" else 1
        if re.search(r"\b(project|developed|built|created|implemented|designed|model|system)\b", low):
            value += 2 if mode == "recruiter" or mode == "tailored" else 1
        if re.search(r"\b(president|leadership|managed|coordinated|organized|achievement)\b", low):
            value += 1.5 if mode in ("general", "recruiter") else 0.5
        if re.search(r"\b(python|java|sql|machine learning|nlp|tensorflow|gradio|fastapi|streamlit)\b", low):
            value += 1.5
        words = set(re.findall(r"[a-zA-Z0-9+#.-]{3,}", low))
        if mode == "tailored" and jd_terms:
            value += 3 * len(words & jd_terms) / max(1, len(words))
        return value

    ranked = sorted(enumerate(lines), key=lambda item: score(item[1]), reverse=True)
    count = 3 if summary_length == "short" else 5
    chosen = [line for _, line in ranked[:count]]
    # Reorder selected lines into original resume order.
    chosen_set = set(chosen)
    chosen = [line for line in lines if line in chosen_set]
    return " ".join(chosen)


def extract_key_strengths(parser_result: Any, max_strengths: int = 6) -> List[str]:
    """Return parser-extracted skills/qualifications that are present in resume text."""
    text = _get_resume_text(parser_result)
    info = parser_result.get("extracted_info", {}) if isinstance(parser_result, dict) else {}
    candidates = []

    if isinstance(info, dict):
        for key in ("skills", "technical_skills", "qualifications", "strengths"):
            value = info.get(key)
            if isinstance(value, list):
                candidates.extend(map(str, value))
            elif isinstance(value, str):
                candidates.extend(re.split(r"[,;|]", value))

    if not candidates and isinstance(parser_result, dict):
        sections = parser_result.get("sections", {})
        if isinstance(sections, dict):
            for heading, content in sections.items():
                if "skill" in str(heading).lower():
                    body = content if isinstance(content, str) else "\n".join(
                        map(str, content or [])
                    )
                    candidates.extend(re.split(r"[,;|\n]", body))

    seen, result = set(), []
    for item in candidates:
        item = item.strip(" •-\t")
        if item and item.lower() in text.lower() and item.lower() not in seen:
            seen.add(item.lower())
            result.append(item)
    return result[:max_strengths]


def _format_contact_information(parser_result: Any, resume_text: str) -> str:
    """Include only name, email, phone, and LinkedIn; never show location or portfolio."""
    details: Dict[str, str] = {}
    info = parser_result.get("extracted_info", {}) if isinstance(parser_result, dict) else {}

    # Use only approved contact keys from parser metadata.
    if isinstance(info, dict):
        for key, value in info.items():
            key_low = str(key).lower().replace("-", "_").replace(" ", "_")
            if not value:
                continue
            if key_low in {"name", "full_name", "candidate_name"}:
                label = "Full Name"
            elif "email" in key_low:
                label = "Email"
            elif "phone" in key_low or "mobile" in key_low or "telephone" in key_low:
                label = "Phone"
            elif "linkedin" in key_low:
                label = "LinkedIn"
            else:
                continue
            details[label] = (
                ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
            )

    patterns = {
        "Email": r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "Phone": r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)",
        "LinkedIn": r"(?:https?://)?(?:www\.)?linkedin\.com/[^\s,;]+",
    }
    for label, pattern in patterns.items():
        match = re.search(pattern, resume_text, flags=re.IGNORECASE)
        if match and label not in details:
            details[label] = match.group(0).rstrip(".)")

    # Name fallback: first non-empty header line, excluding contact/location-like lines.
    sections = parser_result.get("sections", {}) if isinstance(parser_result, dict) else {}
    header = sections.get("header", "") if isinstance(sections, dict) else ""
    header_text = header if isinstance(header, str) else "\n".join(map(str, header or []))
    if "Full Name" not in details:
        for line in header_text.splitlines():
            candidate = line.strip(" •-\t")
            if not candidate:
                continue
            if re.search(patterns["Email"] + "|" + patterns["Phone"] + "|linkedin\.com", candidate, re.I):
                continue
            if re.search(r"\b(sel angor|melaka|johor|penang|hulu langat|durian tunggal|location|address)\b", candidate, re.I):
                continue
            if len(candidate.split()) >= 2 and not re.search(r"https?://|www\.", candidate, re.I):
                details["Full Name"] = candidate
                break

    if not details:
        return "- Contact details were not identified."
    preferred_order = ["Full Name", "Email", "Phone", "LinkedIn"]
    return "\n".join(f"- {label}: {details[label]}" for label in preferred_order if details.get(label))



def _format_candidate_highlights(parser_result: Any, resume_text: str) -> str:
    """
    Create concise, recruiter-useful highlights from parser sections.
    Avoid dumping the whole resume twice or including noisy parser estimates.
    Preserve meaningful facts while pruning low-value details.
    """
    sections = parser_result.get("sections", {}) if isinstance(parser_result, dict) else {}
    info = parser_result.get("extracted_info", {}) if isinstance(parser_result, dict) else {}
    output = []
    used_text = set()

    # Categories to retain and practical rules for reducing clutter.
    priority_order = [
        ("education", ("education", "qualification", "academic")),
        ("skills", ("skill", "technical")),
        ("experience", ("experience", "employment", "internship", "work")),
        ("projects", ("project",)),
        ("leadership & activities", ("leadership", "activity", "activities", "volunteer", "club")),
        ("achievements & certifications", ("achievement", "award", "certification", "certificate", "competition")),
        ("coursework", ("coursework", "course", "subject")),
    ]

    def body_text(value: Any) -> str:
        return value if isinstance(value, str) else "\n".join(map(str, value or []))

    def clean_lines(body: str) -> List[str]:
        lines = []
        for raw in body.splitlines():
            line = raw.strip()
            line = re.sub(r"^[•▪●◦*\-\s]+", "", line).strip()
            if not line or line.lower() in used_text:
                continue
            # Remove obvious low-value boilerplate / repeated summary phrasing.
            if re.match(r"(?i)^(references available upon request|curriculum vitae|resume)$", line):
                continue
            used_text.add(line.lower())
            lines.append(line)
        return lines

    if isinstance(sections, dict):
        for display_name, keywords in priority_order:
            matching = []
            for heading, content in sections.items():
                h = str(heading).lower().replace("_", " ")
                if any(keyword in h for keyword in keywords):
                    matching.extend(clean_lines(body_text(content)))

            if not matching:
                continue

            # Coursework is deliberately concise: retain higher-level/relevant courses,
            # omit basic school subjects and long generic course inventories.
            if display_name == "coursework":
                useful_terms = (
                    "machine learning", "artificial intelligence", "natural language",
                    "computer vision", "image processing", "robotics", "data science",
                    "software engineering", "database", "evolutionary computing",
                    "knowledge-based", "deep learning", "statistics"
                )
                filtered = [
                    line for line in matching
                    if any(term in line.lower() for term in useful_terms)
                ]
                matching = filtered[:8]

            # If the parser section is a long prose paragraph, split it into compact bullets.
            if display_name == "skills":
                # Keep every skill line, but avoid a duplicate list if the parser already
                # presents categories and items separately.
                matching = matching[:30]
            elif display_name in ("projects", "experience", "leadership & activities"):
                matching = matching[:12]
            elif display_name in ("education", "achievements & certifications"):
                matching = matching[:10]

            if matching:
                output.append("### " + display_name.title() + "\n" +
                              "\n".join(f"- {line}" for line in matching))

    # Supplement with explicit resume skill terms missed by parser sections, without
    # dumping all extracted_info (which can contain false estimates or duplicate facts).
    skill_values = []
    if isinstance(info, dict):
        for key, value in info.items():
            if "skill" not in str(key).lower():
                continue
            if isinstance(value, (list, tuple, set)):
                skill_values.extend(map(str, value))
            elif isinstance(value, str):
                skill_values.extend(re.split(r"[,;|]", value))

    additional_skills = []
    has_skills_section = any(
        "skill" in str(heading).lower() and body_text(content).strip()
        for heading, content in (sections.items() if isinstance(sections, dict) else [])
    )
    resume_lower = resume_text.lower()
    if not has_skills_section:
        for item in skill_values:
            item = item.strip(" •-\t")
            if item and item.lower() in resume_lower and item.lower() not in used_text:
                used_text.add(item.lower())
                additional_skills.append(item)
    if additional_skills:
        output.append("### Additional Skills Identified\n" +
                      "\n".join(f"- {skill}" for skill in additional_skills[:30]))

    # If section extraction is sparse, use selected useful resume lines—not a full dump.
    if len(output) < 2:
        useful_lines = []
        for line in resume_text.splitlines():
            line = line.strip(" •▪●◦-*\t")
            if not line or len(line) < 12 or line.lower() in used_text:
                continue
            if re.search(r"(?i)education|degree|cgpa|skill|project|develop|built|experience|president|award|certif|intern|competition", line):
                useful_lines.append(line)
                used_text.add(line.lower())
        if useful_lines:
            output.append("### Other Relevant Resume Details\n" +
                          "\n".join(f"- {line}" for line in useful_lines[:15]))

    return "\n\n".join(output) if output else "- No candidate highlights could be extracted."


def _generate_recruiter_judgement(resume_context: str, job_description: Optional[str]) -> str:
    jd = (job_description or "").strip()
    if not jd:
        prompt = f"""Write exactly ONE concise recruiter judgement paragraph for this candidate.
No job description is supplied, so do not claim role-specific fit. Give a balanced general
impression based only on explicit resume evidence. Mention relevant education, skills,
projects, and leadership if supported. Do not invent facts or say missing evidence means
the candidate lacks a skill.

RESUME EVIDENCE:
{resume_context}
"""
    else:
        prompt = f"""Write exactly ONE paragraph of balanced Recruiter Judgement.
Compare the job description's main requirements with explicit evidence in the resume.
Mention supported strengths and important requirements not clearly evidenced (say
'not evidenced' or 'worth verifying', never claim the candidate lacks them). Do not
invent experience, skills, outcomes, or metrics. Do not make a definitive hiring decision.

JOB DESCRIPTION:
{jd}

RESUME EVIDENCE:
{resume_context}
"""
    judgement = _ollama_generate(prompt).strip()
    # Small local models sometimes return headings or extra sections; retain one paragraph.
    judgement = re.sub(r"(?im)^\s*(?:#{1,6}\s*)?(?:recruiter judgement|assessment)\s*:?\s*", "", judgement)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", judgement) if p.strip()]
    return " ".join(paragraphs).strip()


def summarize_resume(
    parser_result: Any,
    job_description: Optional[str] = None,
    summary_type: str = "recruiter",
    summary_length: str = "short",
    max_sentences: Optional[int] = None,
) -> Dict[str, Any]:
    """Ask Ollama to review parser-extracted information and write the whole profile."""
    notes = []
    try:
        resume_context = _resume_context(parser_result)
        if not resume_context.strip():
            return {
                "summary": "",
                "selected_sentences": [],
                "key_strengths": [],
                "summary_type": "recruiter_profile",
                "summary_length": "structured",
                "notes": ["No usable resume text found."],
            }

        prompt = f"""
TASK:
{PROFILE_PROMPT}

JOB DESCRIPTION / TARGET ROLE:
{(job_description or "").strip() or "No job description supplied. Provide a general candidate impression."}

FULL PARSER OUTPUT AND RESUME EVIDENCE:
{resume_context}

Important:
- Review all parser sections and extracted fields, not just the first section.
- Use the full resume text to verify and supplement parser extraction.
- Produce a useful summary rather than copying the entire resume.
- Keep Contact Information limited to name, email, phone, and LinkedIn.
- Include the Candidate Highlights categories and Recruiter Judgement as instructed.
"""
        summary = _normalize_summary_output(_ollama_generate(prompt))
        if not summary:
            raise RuntimeError("Ollama returned an empty profile.")

        notes.append(f"Full candidate profile generated locally with Ollama model {OLLAMA_MODEL}.")
        if not (job_description or "").strip():
            notes.append("No job description supplied; role-specific fit cannot be assessed.")

    except Exception as exc:
        # Safe fallback preserves the parser text if the model is unavailable.
        summary = (
            "**Contact Information**\n\n"
            + _format_contact_information(parser_result, _get_resume_text(parser_result))
            + "\n\n**Candidate Highlights**\n\n"
            + _format_candidate_highlights(parser_result, _get_resume_text(parser_result))
            + "\n\n**Recruiter Judgement**\n\n"
            + ("Role-specific fit cannot be assessed without a job description."
               if not (job_description or "").strip()
               else "Ollama could not generate a judgement; compare the resume evidence with the job requirements manually.")
        )
        notes.append(f"Ollama generation failed; used factual Python fallback. Details: {exc}")

    selected_sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", summary)
        if part.strip()
    ]
    return {
        "summary": summary,
        "selected_sentences": selected_sentences,
        "key_strengths": extract_key_strengths(parser_result, max_strengths=1000),
        "summary_type": "recruiter_profile",
        "summary_length": "structured",
        "notes": notes,
    }


def run_parser_and_summarize(
    file_path: Optional[str] = None,
    raw_input_text: str = "",
    job_description: str = "",
    role_profile: str = "general",
    custom_skills_txt: str = "",
    custom_skill_file: Optional[str] = None,
    summary_type: str = "recruiter",
    summary_length: str = "detailed",
) -> Dict[str, Any]:
    """
    Explicitly run the complete modules.parser.process_resume() pipeline first,
    then send its FULL result to Ollama for profile organization and judgement.
    """
    try:
        from modules.parser import process_resume
    except ImportError:
        from parser import process_resume

    # This is the parser's full pipeline: extraction, section segmentation,
    # metadata extraction, and resume/JD analysis.
    parser_result = process_resume(
        file_path=file_path,
        raw_input_text=raw_input_text,
        job_description=job_description,
        role_profile=role_profile,
        custom_skills_txt=custom_skills_txt,
        custom_skill_file=custom_skill_file,
    )

    if not isinstance(parser_result, dict) or parser_result.get("error"):
        error = parser_result.get("error", "Parser returned an invalid result.") if isinstance(parser_result, dict) else "Parser returned an invalid result."
        return {
            "summary": "",
            "selected_sentences": [],
            "key_strengths": [],
            "parser_result": parser_result,
            "summary_type": summary_type,
            "summary_length": summary_length,
            "notes": [f"Parser failed: {error}"],
        }

    # Pass the entire result dictionary—not just cleaned_text or one parser field.
    result = summarize_resume(
        parser_result=parser_result,
        job_description=job_description,
        summary_type=summary_type,
        summary_length=summary_length,
    )
    result["parser_result"] = parser_result
    return result


def parse_and_summarize_resume(
    file_path: Optional[str] = None,
    raw_input_text: str = "",
    job_description: str = "",
    role_profile: str = "general",
    custom_skills_txt: str = "",
    custom_skill_file: Optional[str] = None,
    summary_type: str = "recruiter",
    summary_length: str = "detailed",
) -> Dict[str, Any]:
    """
    Run Member 1's process_resume() parser, then pass its result to Ollama.
    Preserves the previous function signature and parser_result return field.
    """
    try:
        from modules.parser import process_resume
    except ImportError:
        from parser import process_resume

    parser_result = process_resume(
        file_path=file_path,
        raw_input_text=raw_input_text,
        job_description=job_description,
        role_profile=role_profile,
        custom_skills_txt=custom_skills_txt,
        custom_skill_file=custom_skill_file,
    )

    if parser_result.get("error"):
        return {
            "summary": "",
            "selected_sentences": [],
            "key_strengths": [],
            "parser_result": parser_result,
            "summary_type": summary_type,
            "summary_length": summary_length,
            "notes": [parser_result["error"]],
        }

    result = summarize_resume(
        parser_result,
        job_description=job_description,
        summary_type=summary_type,
        summary_length=summary_length,
    )
    result["parser_result"] = parser_result
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Run the full resume parser pipeline, then organize the profile with Ollama."
    )
    parser.add_argument(
        "--resume",
        default="sample_data/CV_NURINIMAN.pdf",
        help="Resume file path (PDF, DOCX, or TXT). Default: sample_data/CV_NURINIMAN.pdf",
    )
    parser.add_argument(
        "--jd",
        default="",
        help="Optional job description text for recruiter judgement.",
    )
    parser.add_argument(
        "--role-profile",
        default="programming",
        help="Parser role profile, e.g. general, programming, accounting, healthcare.",
    )
    args = parser.parse_args()

    resume_path = Path(args.resume)
    if not resume_path.exists():
        print(f"Resume file not found: {resume_path}")
        print("Pass a path with: python summarizer.py --resume path/to/resume.pdf")
        raise SystemExit(1)

    result = run_parser_and_summarize(
        file_path=str(resume_path),
        job_description=args.jd,
        role_profile=args.role_profile,
        summary_type="recruiter",
        summary_length="detailed",
    )

    print("\n========== RECRUITER CANDIDATE PROFILE ==========")
    print(result.get("summary", ""))