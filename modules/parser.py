import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

try:
    from docx import Document
except ImportError:
    Document = None


MAX_FILE_SIZE_MB = 10
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

SECTION_PATTERNS: Dict[str, List[str]] = {
    "summary": [
        r"^(summary|professional summary|career summary|objective|career objective|profile|about me)$"
    ],
    "experience": [
        r"^(experience|work experience|professional experience|internship experience|employment|employment history|work history|career history|internships?)$"
    ],
    "education": [
        r"^(education|academic background|academic qualifications|qualifications|degrees?|educational background)$"
    ],
    "skills": [
        r"^(skills|technical skills|core competencies|technologies|tools|stack|competencies|key skills)$"
    ],
    "projects": [
        r"^(projects?|academic projects?|key projects?|portfolio|"
        r"technical projects(?:\s*&\s*leadership)?|"
        r"projects?\s*&\s*leadership)$"
    ],
    "leadership": [
        r"^(leadership|leadership & activities|leadership and activities|leadership & achievements|leadership and achievements|extracurricular activities|volunteer experience|activities)$"
    ],
    "certifications": [
        r"^(certifications?|certificates?|awards?|achievements?|training|co-curricular|co curricular|co-curricular activities)$"
    ],
}

STRONG_ACTION_VERBS: List[str] = [
    "developed", "built", "designed", "implemented", "led", "managed", "created",
    "improved", "optimized", "automated", "analyzed", "engineered", "deployed",
    "collaborated", "reduced", "increased", "delivered", "architected", "resolved",
    "streamlined", "spearheaded", "trained", "evaluated",
]


def validate_file(file_path: Optional[str]) -> Tuple[bool, str]:
    """Validate file existence, extension, and size."""
    if not file_path:
        return False, "No file provided."

    if not os.path.exists(file_path):
        return False, f"File not found: {file_path}"

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return (
            False,
            f"Unsupported file type '{ext}'. Please upload PDF, DOCX, or TXT.",
        )

    size_bytes = os.path.getsize(file_path)
    if size_bytes == 0:
        return False, "The uploaded file is empty (0 bytes)."

    size_mb = size_bytes / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return (
            False,
            f"File size ({size_mb:.2f} MB) exceeds the {MAX_FILE_SIZE_MB} MB limit.",
        )

    return True, "OK"


def extract_text_from_file(file_path: str) -> Tuple[str, List[str]]:
    """Extract raw text from PDF, DOCX, or TXT and collect extraction warnings."""
    warnings: List[str] = []
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if not text.strip():
            warnings.append("TXT file contains no readable text.")
        return text, warnings

    if ext == ".docx":
        if Document is None:
            raise ImportError(
                "python-docx is not installed. Install with: pip install python-docx"
            )
        doc = Document(file_path)
        parts: List[str] = []

        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())

        for table in doc.tables:
            for row in table.rows:
                row_cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if row_cells:
                    parts.append(" | ".join(row_cells))

        text = "\n".join(parts)
        if not text.strip():
            warnings.append("DOCX file appears empty or contains only non-text elements.")
        return text, warnings

    if ext == ".pdf":
        if fitz is None:
            raise ImportError(
                "PyMuPDF (fitz) is not installed. Install with: pip install pymupdf"
            )
        doc = fitz.open(file_path)
        page_texts: List[str] = []
        empty_pages = 0

        for page in doc:
            blocks = [
                block
                for block in page.get_text("blocks")
                if len(block) >= 5 and str(block[4]).strip()
            ]
            blocks.sort(key=lambda block: (round(float(block[1]), 1), round(float(block[0]), 1)))
            page_str = "\n".join(str(block[4]).strip() for block in blocks)

            if not page_str.strip():
                empty_pages += 1
                continue
            page_texts.append(page_str)

        doc.close()
        text = "\n\n".join(page_texts)

        if not text.strip():
            warnings.append(
                "No selectable text found in PDF. It may be a scanned/image-based PDF."
            )
        elif empty_pages > 0:
            warnings.append(
                f"{empty_pages} PDF page(s) had no selectable text (possible scanned page or graphic layout)."
            )
        return text, warnings

    return "", ["Unsupported file format."]


def clean_resume_text(raw_text: str) -> str:
    """Clean extracted text while preserving line structure and section headings."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"^[\s•▪▸▹●○◦*❖➢➤➔]+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)

    lines = text.split("\n")
    cleaned_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^(page\s+\d+(\s+of\s+\d+)?|\d+\s*/\s*\d+)$", stripped, re.IGNORECASE):
            continue
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _match_heading(line: str) -> Optional[str]:
    """Return canonical section name if line matches a known resume heading."""
    candidate = re.sub(r"[:\-–—|]+$", "", line.strip()).strip().lower()
    if not candidate or len(candidate) > 45 or len(candidate.split()) > 5:
        return None

    for section_name, patterns in SECTION_PATTERNS.items():
        for pat in patterns:
            if re.match(pat, candidate, re.IGNORECASE):
                return section_name
    return None


def segment_sections(cleaned_text: str) -> Dict[str, str]:
    """Segment cleaned resume text into logical sections."""
    sections: Dict[str, List[str]] = {"header": []}
    current_section = "header"

    for line in cleaned_text.split("\n"):
        if not line:
            if (
                current_section in sections
                and sections[current_section]
                and sections[current_section][-1] != ""
            ):
                sections[current_section].append("")
            continue

        matched = _match_heading(line)
        if matched:
            current_section = matched
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    result: Dict[str, str] = {}
    for sec, lines in sections.items():
        joined = "\n".join(lines).strip()
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        if joined:
            result[sec] = joined

    return result


def list_skill_profiles() -> List[str]:
    """List available role profiles from config/skills."""
    profile_dir = Path(__file__).resolve().parent.parent / "config" / "skills"
    if not profile_dir.exists():
        return []
    return sorted(
        path.stem for path in profile_dir.glob("*.txt")
        if path.is_file()
    )


def load_skills_from_txt(file_path: Optional[str] = None, txt_content: Optional[str] = None) -> List[str]:
    """Load unique skills or requirements from a text file or multiline text."""
    content = txt_content or ""
    if file_path:
        path = Path(file_path)
        if path.exists() and path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace")

    skills: List[str] = []
    seen = set()
    for line in content.splitlines():
        skill = line.strip()
        if not skill or skill.startswith("#"):
            continue
        key = skill.lower()
        if key not in seen:
            seen.add(key)
            skills.append(skill)
    return skills


def get_skill_bank(
    role_profile: Optional[str] = None,
    custom_skills_txt: str = "",
    custom_skill_file: Optional[str] = None,
) -> List[str]:
    """Build a skill bank from a role profile plus optional company customizations."""
    profile_dir = Path(__file__).resolve().parent.parent / "config" / "skills"
    profile_name = (role_profile or "general").strip().lower() or "general"
    profile_name = re.sub(r"[^a-z0-9_-]", "_", profile_name)
    profile_path = profile_dir / f"{profile_name}.txt"

    if not profile_path.exists():
        profile_name = "general"
        profile_path = profile_dir / "general.txt"

    bank = load_skills_from_txt(str(profile_path))
    if custom_skills_txt.strip():
        bank.extend(load_skills_from_txt(txt_content=custom_skills_txt))
    if custom_skill_file:
        bank.extend(load_skills_from_txt(custom_skill_file))

    unique: List[str] = []
    seen = set()
    for skill in bank:
        key = skill.lower()
        if key not in seen:
            seen.add(key)
            unique.append(skill)
    return unique


def extract_skills(text: str, skill_bank: Optional[List[str]] = None) -> List[str]:
    """Extract skills using a config-loaded bank or the default general profile."""
    bank = skill_bank if skill_bank is not None else get_skill_bank("general")
    lower_text = text.lower()
    found: List[str] = []

    for skill in bank:
        escaped = re.escape(skill.lower())
        if skill.lower() in {"c++", "c#", "node.js"}:
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        else:
            pattern = rf"\b{escaped}\b"

        if re.search(pattern, lower_text):
            found.append(skill)

    seen = set()
    unique_skills: List[str] = []
    for s in found:
        key = s.lower()
        if key not in seen:
            seen.add(key)
            canonical_names = {
                "javascrip": "JavaScript",
                "javascript": "JavaScript",
                "reac": "React",
                "react": "React",
                "git": "Git",
                "github": "GitHub",
                "mysql": "MySQL",
                "html": "HTML",
                "css": "CSS",
                "sql": "SQL",
                "api": "API",
            }
            display_name = canonical_names.get(key)
            if not display_name:
                display_name = (
                    s.title()
                    if len(s) > 3 and not s.isupper()
                    else s.upper()
                    if len(s) <= 4
                    else s
                )
            unique_skills.append(display_name)

    return unique_skills


def estimate_years_of_experience(
    text: str,
    sections: Optional[Dict[str, str]] = None,
) -> float:
    """Estimate experience from the experience section only, not education dates."""
    if sections is not None:
        experience_text = sections.get("experience", "")
        if not experience_text:
            return 0.0
    else:
        experience_text = text or ""

    # Prefer explicit durations such as "3 months" or "2 years".
    durations = re.findall(
        r"\b(\d+(?:\.\d+)?)\s*(years?|yrs?|months?|mos?)\b",
        experience_text,
        flags=re.IGNORECASE,
    )
    if durations:
        total_years = 0.0
        for value, unit in durations:
            amount = float(value)
            unit = unit.lower()
            total_years += amount / 12.0 if unit.startswith(("month", "mo")) else amount
        return round(total_years, 1)

    month_numbers = {
        "jan": 1, "january": 1, "feb": 2, "february": 2,
        "mar": 3, "march": 3, "apr": 4, "april": 4,
        "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
        "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11,
        "dec": 12, "december": 12,
    }
    month_pattern = (
        r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|"
        r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
    )
    month_ranges = re.findall(
        rf"\b({month_pattern})\s+(19\d{{2}}|20\d{{2}})\s*"
        rf"(?:-|–|—|to)\s*({month_pattern})\s+(19\d{{2}}|20\d{{2}})\b",
        experience_text,
        flags=re.IGNORECASE,
    )
    total_months = 0
    for start_month, start_year, end_month, end_year in month_ranges:
        start_m = month_numbers[start_month.lower()[:3]]
        end_m = month_numbers[end_month.lower()[:3]]
        span = (int(end_year) - int(start_year)) * 12 + end_m - start_m + 1
        if 0 < span <= 480:
            total_months += span
    if total_months:
        return round(total_months / 12.0, 1)

    year_ranges = re.findall(
        r"\b(19\d{2}|20\d{2})\s*(?:-|–|—|to)\s*(19\d{2}|20\d{2}|present|current|now)\b",
        experience_text,
        flags=re.IGNORECASE,
    )
    for start_str, end_str in year_ranges:
        start_year = int(start_str)
        end_year = 2026 if end_str.lower() in {"present", "current", "now"} else int(end_str)
        span = end_year - start_year
        if 0 < span <= 45:
            total_months += span * 12

    return round(total_months / 12.0, 1)




def extract_metadata(
    cleaned_text: str,
    sections: Dict[str, str],
    skill_bank: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Extract non-sensitive contact hints, skills, experience estimate, education, and roles."""
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", cleaned_text)
    phone_match = re.search(
        r"(\+?\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}", cleaned_text
    )
    links = re.findall(
        r"https?://[^\s)]+|(?:github\.com|linkedin\.com)/[^\s)]+", cleaned_text, re.IGNORECASE
    )

    skills_source = sections.get("skills", "") + "\n" + cleaned_text
    skills = extract_skills(skills_source, skill_bank)

    edu_lines: List[str] = []
    if "education" in sections:
        edu_lines = [
            ln.lstrip("- ").strip() for ln in sections["education"].split("\n") if ln.strip()
        ]

    role_lines: List[str] = []
    exp_section = sections.get("experience", "")
    if exp_section:
        for ln in exp_section.split("\n"):
            s = ln.strip()
            if s and not s.startswith("- "):
                role_lines.append(s)

    return {
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0).strip() if phone_match else None,
        "links": list(dict.fromkeys(links)),
        "estimated_years_experience": estimate_years_of_experience(cleaned_text, sections),
        "skills": skills,
        "education_lines": edu_lines[:6],
        "role_lines": role_lines[:8],
    }


def extract_explicit_jd_requirements(job_description: str) -> List[str]:
    """Extract niche explicit requirements that are not present in a profile."""
    if not job_description.strip():
        return []

    text = job_description.strip()
    requirements: List[str] = []

    looking_match = re.search(
        r"^looking\s+for\s+[^,.]*?\b(?:with|who\s+(?:has|have))\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if looking_match:
        requirements.append(looking_match.group(1))

    for prefix_pattern in (
        r"\b(?:experience\s+(?:with|in)|knowledge\s+(?:of|in)|"
        r"proficient\s+(?:with|in)|skilled\s+(?:with|in)|"
        r"expertise\s+(?:with|in)|required\s+(?:skills?|requirements?)?|"
        r"must\s+have)\b\s*[:\-]?",
    ):
        for match in re.finditer(prefix_pattern, text, flags=re.IGNORECASE):
            requirements.append(text[match.end():].split(".", 1)[0])

    if not requirements:
        requirements.append(text)

    cleaned: List[str] = []
    seen = set()
    for requirement in requirements:
        for item in re.split(r"\s*(?:,|;|\n|\band\b|\bor\b)\s*", requirement):
            candidate = re.sub(
                r"^(?:and\s+|or\s+|with\s+|in\s+|for\s+)",
                "",
                item.strip(),
                flags=re.IGNORECASE,
            )
            candidate = re.sub(
                r"\s+(?:experience|skills?|knowledge|proficiency)\s*$",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip(" .:-")
            candidate = re.sub(
                r"\s+(?:experience|skills?|knowledge|proficiency)\b",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip(" .:-")
            if len(candidate) < 2 or len(candidate) > 80:
                continue
            if len(candidate.split()) > 8:
                continue
            if candidate.lower().startswith(("looking for ", "seeking ", "the ideal")):
                continue
            key = candidate.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(candidate)
    return cleaned


def analyze_resume(
    cleaned_text: str,
    sections: Dict[str, str],
    extracted_info: Dict[str, Any],
    job_description: str = "",
    role_profile: str = "general",
    custom_skills_txt: str = "",
    custom_skill_file: Optional[str] = None,
    skill_bank: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Perform JD skill matching, action verb/impact analysis, and readiness scoring."""
    resume_skills_set = {s.lower() for s in extracted_info.get("skills", [])}

    bank = skill_bank if skill_bank is not None else get_skill_bank(
        role_profile=role_profile,
        custom_skills_txt=custom_skills_txt,
        custom_skill_file=custom_skill_file,
    )
    jd_skills: List[str] = []
    seen_jd = set()

    for requirement in load_skills_from_txt(txt_content=custom_skills_txt):
        key = requirement.lower()
        if key not in seen_jd:
            seen_jd.add(key)
            jd_skills.append(requirement)
    if custom_skill_file:
        for requirement in load_skills_from_txt(custom_skill_file):
            key = requirement.lower()
            if key not in seen_jd:
                seen_jd.add(key)
                jd_skills.append(requirement)

    for skill in extract_skills(job_description, bank) if job_description.strip() else []:
        key = skill.lower()
        if key not in seen_jd:
            seen_jd.add(key)
            jd_skills.append(skill)
    for requirement in extract_explicit_jd_requirements(job_description):
        key = requirement.lower()
        if key not in seen_jd:
            seen_jd.add(key)
            jd_skills.append(requirement)

    jd_skills_set = {s.lower() for s in jd_skills}

    matched_skills: List[str] = []
    missing_skills: List[str] = []

    if jd_skills_set:
        for s in jd_skills:
            if s.lower() in resume_skills_set or re.search(
                rf"\b{re.escape(s.lower())}\b", cleaned_text.lower()
            ):
                matched_skills.append(s)
            else:
                missing_skills.append(s)
        jd_match_pct = round((len(matched_skills) / len(jd_skills_set)) * 100.0, 1)
    else:
        jd_match_pct = 0.0

    lower_text = cleaned_text.lower()
    action_verbs_found = [
        v.title()
        for v in STRONG_ACTION_VERBS
        if re.search(rf"\b{re.escape(v)}\b", lower_text)
    ]

    quantified_matches = re.findall(
        r"\b(?:rm|myr|\d+(?:\.\d+)?)\s*(?:%|percent|x|\+|k|m|million|billion|hours?|hrs?|days?|weeks?|months?|years?|users?|clients?|accounts?|audits?|projects?|rm|myr)\b"
        r"|(?:rm|myr)\s*\d+(?:[,.]\d+)*",
        lower_text,
    )
    quantified_count = len(quantified_matches)

    score = 0
    core_present = sum(
        1 for sec in ("summary", "experience", "education", "skills") if sec in sections
    )
    score += min(30, core_present * 8)
    score += min(25, len(resume_skills_set) * 3)
    score += min(12, len(action_verbs_found) * 2)
    score += min(13, quantified_count * 3)

    if jd_skills_set:
        score += round((jd_match_pct / 100.0) * 20)
    else:
        score += 10

    readiness_score = max(0, min(100, int(score)))

    strengths: List[str] = []
    suggestions: List[str] = []

    if core_present >= 3:
        strengths.append("Well-structured resume covering key sections.")
    else:
        suggestions.append(
            "Add or clearly label missing standard sections (Summary, Experience, Education, Skills)."
        )

    if len(resume_skills_set) >= 4:
        strengths.append(f"Identified {len(resume_skills_set)} relevant skills/technologies.")
    else:
        suggestions.append("Include a clearer list of technical and domain skills.")

    if quantified_count >= 2:
        strengths.append(
            f"Includes {quantified_count} measurable metrics/numbers to demonstrate impact."
        )
    else:
        suggestions.append(
            "Add quantifiable achievements (e.g., percentages, time saved, accuracy, or scale)."
        )

    if action_verbs_found:
        strengths.append(
            f"Uses strong action verbs such as {', '.join(action_verbs_found[:5])}."
        )
    else:
        suggestions.append(
            "Start bullet points with strong action verbs (e.g., Developed, Implemented, Improved)."
        )

    if job_description.strip():
        if missing_skills:
            suggestions.append(
                f"Consider highlighting or gaining experience in JD skills: {', '.join(missing_skills[:6])}."
            )
        elif matched_skills:
            strengths.append("Strong skill overlap with the provided job description.")

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "jd_match_percentage": jd_match_pct,
        "action_verbs_found": action_verbs_found,
        "quantified_bullets_count": quantified_count,
        "readiness_score": readiness_score,
        "strengths": strengths,
        "suggestions": suggestions,
    }


def process_resume(
    file_path: Optional[str] = None,
    raw_input_text: str = "",
    job_description: str = "",
    role_profile: str = "general",
    custom_skills_txt: str = "",
    custom_skill_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Main entry point called by Gradio UI / other NLP modules."""
    warnings: List[str] = []
    raw_text = ""

    if file_path:
        is_valid, msg = validate_file(file_path)
        if not is_valid:
            return {
                "error": msg,
                "raw_text": "",
                "cleaned_text": "",
                "sections": {},
                "extracted_info": {},
                "analysis": {},
                "warnings": [msg],
            }
        raw_text, file_warnings = extract_text_from_file(file_path)
        warnings.extend(file_warnings)
    elif raw_input_text and raw_input_text.strip():
        raw_text = raw_input_text
    else:
        err = "Please upload a resume (PDF, DOCX, TXT) or paste resume text."
        return {
            "error": err,
            "raw_text": "",
            "cleaned_text": "",
            "sections": {},
            "extracted_info": {},
            "analysis": {},
            "warnings": [err],
        }

    cleaned_text = clean_resume_text(raw_text)
    if not cleaned_text:
        err = "Resume text is empty after cleaning."
        return {
            "error": err,
            "raw_text": raw_text,
            "cleaned_text": "",
            "sections": {},
            "extracted_info": {},
            "analysis": {},
            "warnings": warnings + [err],
        }

    sections = segment_sections(cleaned_text)
    skill_bank = get_skill_bank(
        role_profile=role_profile,
        custom_skills_txt=custom_skills_txt,
        custom_skill_file=custom_skill_file,
    )
    extracted_info = extract_metadata(cleaned_text, sections, skill_bank)
    analysis = analyze_resume(
        cleaned_text=cleaned_text,
        sections=sections,
        extracted_info=extracted_info,
        job_description=job_description,
        role_profile=role_profile,
        custom_skills_txt=custom_skills_txt,
        custom_skill_file=custom_skill_file,
        skill_bank=skill_bank,
    )

    return {
        "error": None,
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "sections": sections,
        "extracted_info": extracted_info,
        "analysis": analysis,
        "warnings": warnings,
    }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    resume_path = base_dir / "sample_data" / "CV_NURINIMAN.pdf"
    company_requirements = base_dir / "config" / "company_requirements.txt"

    result = process_resume(
        file_path=str(resume_path),
        role_profile="programming",
        custom_skill_file=str(company_requirements),
    )

    print("Skill Profiles:", list_skill_profiles())
    programming_skills = load_skills_from_txt(
        str(base_dir / "config" / "skills" / "programming.txt")
    )
    print("Programming Profile Skills:", len(programming_skills))

    print("\nCV_NURINIMAN (programming profile)")
    if result.get("error"):
        print("ERROR:", result["error"])
    else:
        print("Readiness Score:", result["analysis"]["readiness_score"])
        print("JD Match %:", result["analysis"]["jd_match_percentage"])
        print("Matched Skills:", result["analysis"]["matched_skills"])
        print("Missing Skills:", result["analysis"]["missing_skills"])
        print("Sections Found:", list(result["sections"].keys()))
        print("Education:", result["extracted_info"]["education_lines"])
        print("Roles:", result["extracted_info"]["role_lines"])
        print("Action Verbs:", result["analysis"]["action_verbs_found"])
        print("Quantified Count:", result["analysis"]["quantified_bullets_count"])
        print("Warnings:", result["warnings"])