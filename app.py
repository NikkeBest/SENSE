import os
import tempfile
import re
from pathlib import Path

import streamlit as st

from modules.parser import list_skill_profiles, process_resume
from summarizer import summarize_resume
from chatbot import STARTER_QUESTIONS, answer_question


st.set_page_config(
    page_title="SENSE - Resume Analyzer and Summarizer",
    page_icon="📄",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f1f5f9; }
    .block-container { max-width: 1360px; padding-top: 2rem; }
    .sense-banner {
        background: linear-gradient(120deg, #0f294a 0%, #1d4ed8 65%, #2563eb 100%);
        color: white; padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;
    }
    .sense-banner h1 { color: white; margin: 0; }
    .sense-banner p { color: #dbeafe; margin: 6px 0 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sense-banner">
      <h1>SENSE: Smart Resume Analyzer and Summarizer</h1>
      <p>Parse, score, match, and summarize resumes in one place.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

profiles = list_skill_profiles() or ["general"]
default_profile = "programming" if "programming" in profiles else profiles[0]


def build_report_text(result: dict, summary_text: str, role_profile: str, jd_provided: bool = True) -> str:
    analysis = result.get("analysis", {})
    info = result.get("extracted_info", {})
    summary_text = (summary_text or "").replace("\\r\\n", "\n").replace("\\n", "\n")
    summary_text = summary_text.replace("**", "").replace("__", "")
    summary_text = re.sub(r"(?m)^#{1,6}\\s*", "", summary_text)
    summary_text = re.sub(r"(?m)^\\s*(?:[-•]\\s*){2,}", "- ", summary_text)
    jd_match_text = f"{analysis.get('jd_match_percentage', 0.0)}%" if jd_provided else "Not calculated (no job description provided)"
    strengths = analysis.get("strengths", [])
    suggestions = analysis.get("suggestions", [])
    return "\n".join(
        [
            "SENSE Resume Analysis and Summary Report",
            "=" * 42,
            f"Target Profile: {role_profile}",
            f"Readiness Score: {analysis.get('readiness_score', 0)} / 100",
            f"JD Match: {jd_match_text}",
            f"Estimated Experience: {info.get('estimated_years_experience', 0.0)} year(s)",
            "",
            "EXECUTIVE SUMMARY",
            "-" * 20,
            summary_text,
            "",
            "MATCHED SKILLS",
            "-" * 20,
            ", ".join(analysis.get("matched_skills", [])) or "None",
            "",
            "MISSING SKILLS",
            "-" * 20,
            ", ".join(analysis.get("missing_skills", [])) or "None",
            "",
            "ACTION VERBS FOUND",
            "-" * 20,
            ", ".join(analysis.get("action_verbs_found", [])) or "None",
            "",
            "STRENGTHS",
            "-" * 20,
            *[f"- {item}" for item in strengths],
            "",
            "SUGGESTIONS",
            "-" * 20,
            *[f"- {item}" for item in suggestions],
        ]
    )


def run_pipeline(uploaded_file, raw_text, role_profile, job_description, custom_skills):
    temp_path = None
    try:
        file_path = None
        if uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name
            file_path = temp_path

        parser_result = process_resume(
            file_path=file_path,
            raw_input_text=raw_text or "",
            job_description=job_description or "",
            role_profile=role_profile or "general",
            custom_skills_txt=custom_skills or "",
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if parser_result.get("error"):
        return parser_result, None

    # The summarizer tries the configured Ollama model. On Streamlit Cloud,
    # where a local Ollama server is normally absent, it uses its built-in
    # extractive fallback instead.
    summary_result = summarize_resume(
        parser_result,
        job_description=job_description or "",
        summary_type="recruiter",
        summary_length="detailed",
    )
    return parser_result, summary_result


tab_analyzer, tab_about, tab_chatbot = st.tabs(
    ["Resume Analyzer and Summarizer", "Project Info / About", "Portal Assistant"]
)

with tab_analyzer:
    st.subheader("Analyze your resume")
    left, right = st.columns([1, 1], gap="large")

    with left:
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF, DOCX, or TXT - max 10 MB)",
            type=["pdf", "docx", "txt"],
        )
        raw_resume_text = st.text_area(
            "Or Paste Resume Text",
            placeholder="Paste your resume text here if not uploading a file...",
            height=150,
        )
        role_profile = st.selectbox(
            "Target Role Profile",
            profiles,
            index=profiles.index(default_profile),
        )
        job_description = st.text_area(
            "Job Description (Optional)",
            placeholder="Paste a target job description to check skill match...",
            height=120,
        )
        custom_skills = st.text_area(
            "Custom Required Skills (Optional, one per line)",
            placeholder="Python\nDocker\nFastAPI",
            height=100,
        )

        analyze_clicked = st.button(
            "Analyze and Summarize",
            type="primary",
            use_container_width=True,
        )

        if analyze_clicked:
            if uploaded_file is None and not raw_resume_text.strip():
                st.error("Please upload a resume or paste resume text.")
            else:
                with st.spinner("Parsing and summarizing the resume..."):
                    try:
                        parser_result, summary_result = run_pipeline(
                            uploaded_file,
                            raw_resume_text,
                            role_profile,
                            job_description,
                            custom_skills,
                        )
                        st.session_state["sense_parser_result"] = parser_result
                        st.session_state["sense_summary_result"] = summary_result
                        st.session_state["sense_role_profile"] = role_profile
                        st.session_state["sense_jd_provided"] = bool((job_description or "").strip())
                    except Exception as exc:
                        st.session_state.pop("sense_parser_result", None)
                        st.session_state.pop("sense_summary_result", None)
                        st.error(f"Processing failed: {exc}")

    with right:
        parser_result = st.session_state.get("sense_parser_result")
        summary_result = st.session_state.get("sense_summary_result")
        if parser_result:
            if parser_result.get("error"):
                st.error(parser_result["error"])
            else:
                if parser_result.get("warnings"):
                    for warning in parser_result["warnings"]:
                        st.warning(warning)
                else:
                    st.success("Resume processed successfully.")

                analysis = parser_result.get("analysis", {})
                info = parser_result.get("extracted_info", {})
                metric_cols = st.columns(4)
                metric_cols[0].metric("Readiness Score", f"{analysis.get('readiness_score', 0)} / 100")
                jd_match_value = (
                    f"{analysis.get('jd_match_percentage', 0.0)}%"
                    if st.session_state.get("sense_jd_provided", False)
                    else "N/A"
                )
                metric_cols[1].metric("JD Match", jd_match_value)
                metric_cols[2].metric("Quantified Metrics", analysis.get("quantified_bullets_count", 0))
                metric_cols[3].metric("Experience", f"{info.get('estimated_years_experience', 0.0)} yr(s)")

                st.caption(
                    "Sections detected: "
                    + (", ".join(k.title() for k in parser_result.get("sections", {}).keys()) or "None")
                )

                st.markdown("### Executive Summary")
                if summary_result:
                    st.markdown(summary_result.get("summary", "") or "No summary was generated.")
                    for note in summary_result.get("notes", []):
                        st.caption(note)
                else:
                    st.info("Summary is not available.")

                st.markdown("### Skills and Feedback")
                st.markdown(
                    "**All Detected Skills:** "
                    + (", ".join(info.get("skills", [])) or "None detected")
                )
                st.markdown(
                    "**Matched JD Skills:** "
                    + (", ".join(analysis.get("matched_skills", [])) or "None detected")
                )
                st.markdown(
                    "**Missing JD Skills:** "
                    + (", ".join(analysis.get("missing_skills", [])) or "None")
                )
                st.markdown(
                    "**Strong Action Verbs:** "
                    + (", ".join(analysis.get("action_verbs_found", [])) or "None detected")
                )
                st.markdown("**Strengths**")
                if analysis.get("strengths"):
                    for item in analysis["strengths"]:
                        st.write(f"- {item}")
                else:
                    st.write("No strengths flagged yet.")
                st.markdown("**Suggestions**")
                if analysis.get("suggestions"):
                    for item in analysis["suggestions"]:
                        st.write(f"- {item}")
                else:
                    st.write("No suggestions.")

                report_text = build_report_text(
                    parser_result,
                    summary_result.get("summary", "") if summary_result else "",
                    st.session_state.get("sense_role_profile", "general"),
                    st.session_state.get("sense_jd_provided", False),
                )
                st.download_button(
                    "Download Full Report (.txt)",
                    data=report_text,
                    file_name="SENSE_Resume_Report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
        else:
            st.info("Upload a resume or paste text, then click Analyze and Summarize.")

with tab_about:
    st.markdown("## About SENSE")
    st.write(
        "SENSE is an NLP-powered web portal that helps users analyze resumes against "
        "target roles and generate recruiter-friendly candidate profiles."
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Target Users")
        st.write("- University students and job seekers")
        st.write("- Recruiters and HR teams")
        st.write("- University career centres")
        st.markdown("### How to Use It")
        st.write("1. Open the Resume Analyzer and Summarizer tab.")
        st.write("2. Upload a PDF, DOCX, or TXT resume, or paste resume text.")
        st.write("3. Choose a target role profile and optionally add a job description.")
        st.write("4. Click Analyze and Summarize, review the results, and download the report.")
    with col_b:
        st.markdown("### NLP Pipeline")
        st.write("1. Document ingestion and text cleaning using PyMuPDF or python-docx.")
        st.write("2. Resume section segmentation and skill extraction.")
        st.write("3. Readiness scoring and job-description skill matching.")
        st.write("4. Recruiter-focused summarization using Ollama when available, with an extractive fallback.")
        st.write("5. Portal Assistant using TF-IDF and cosine similarity.")

with tab_chatbot:
    st.markdown("## SENSE Portal Assistant")
    st.write("Ask about supported file formats, the NLP pipeline, scoring, privacy, or portal features.")

    with st.expander("Suggested questions"):
        for question in STARTER_QUESTIONS:
            st.write(f"- {question}")

    if "sense_chat_history" not in st.session_state:
        st.session_state["sense_chat_history"] = []

    for message in st.session_state["sense_chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a question about SENSE...")
    if prompt:
        st.session_state["sense_chat_history"].append(
            {"role": "user", "content": prompt}
        )
        reply, target_tab, _score = answer_question(prompt)
        if target_tab:
            reply += "\n\n*Use the Resume Analyzer and Summarizer tab to access that feature.*"
        st.session_state["sense_chat_history"].append(
            {"role": "assistant", "content": reply}
        )
        st.rerun()
