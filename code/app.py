import numpy as np
import pandas as pd
import streamlit as st

from src import analytics, config
from src.data import load_jobs
from src.feedback import FeedbackRanker
from src.profile import CandidateProfile
from src.rank import JobRanker
from src import llm
from src.resume_parse import extract_text_from_bytes
from src.resume_profile import parse_resume, ResumeProfile
from src.resume import tailor_resume, cover_letter, gap_analysis
from src.resume_pdf import markdown_to_pdf
from src.resume_docx import markdown_to_docx


st.set_page_config(page_title="JobPilot Codex", layout="wide")


@st.cache_data
def cached_jobs():
    return load_jobs()


@st.cache_resource
def cached_ranker(jobs):
    return JobRanker(jobs)


@st.cache_data(show_spinner="Parsing resume...")
def cached_resume(name: str, data: bytes, use_llm: bool):
    """Parse once per (file, llm-mode) — cached by content, so we don't re-parse
    or re-call the LLM on every Streamlit rerun."""
    text = extract_text_from_bytes(name, data)
    return text, parse_resume(text, use_llm=use_llm)


def fill_form_from_resume(rp: ResumeProfile):
    """Pre-fill the profile form from a parsed resume."""
    target = rp.target_role or rp.latest_title   # stated/inferred target, not job history
    if target:
        st.session_state.f_target_roles = target
    if rp.skills:
        st.session_state.f_skills = ", ".join(rp.skills)
    if rp.summary:
        st.session_state.f_background = rp.summary
    yrs = int(rp.total_years)
    st.session_state.f_years_range = (0, max(2, min(15, yrs + 2)))
    si = config.SENIORITY_ORDER.get(rp.inferred_seniority, 2)
    st.session_state.f_seniority_range_idx = (0, min(5, si + 1))


if not config.JOBS_CSV.exists() or not config.EMBEDDINGS_NPY.exists():
    st.error("Missing artifacts. Run `python build.py --techmap-json <dump>` first.")
    st.stop()

jobs = cached_jobs()
ranker = cached_ranker(jobs)

if "feedback" not in st.session_state:
    st.session_state.feedback = FeedbackRanker()
    st.session_state.accepted = []
    st.session_state.rejected = []
if "selected_job" not in st.session_state:
    st.session_state.selected_job = None
    st.session_state.selected_resume_struct = None
if "resume_struct" not in st.session_state:
    st.session_state.resume_struct = ResumeProfile()

st.title("JobPilot Codex")
st.caption("Independent rebuild: resume-aware matching, strict filters, dense retrieval, adaptive ranking.")

PRESETS = {
    "Aisha": dict(
        background="Data Analyst, 3 years at a mid-size retail company. Wants to pivot to ML Engineering.",
        skills="Python, SQL, pandas, scikit-learn, basic PyTorch. No production ML experience.",
        target_roles="ML Engineer, Applied Scientist, Data Scientist (ML-focused)",
        locations="San Francisco, San Jose, Oakland, Palo Alto, Mountain View, Santa Clara, Sunnyvale, Fremont, Berkeley, Redwood City, Menlo Park, Cupertino, Milpitas, South San Francisco, San Mateo, Foster City, Bay Area",
        min_salary=140000,
        seniority_range=(0, 2),
        years_range=(0, 4),
        remote_scope="can_bypass_location",
        exclude_contract=False,
        require_sponsorship=False,
        min_company_size=0,
        dealbreakers="defence, defense, military, Lockheed, Raytheon",
    ),
    "Marcus": dict(
        background="Recent MSBA graduate, UC Davis. No full-time experience. 2 analytics internships.",
        skills="Python, R, SQL, Tableau, PySpark, basic NLP.",
        target_roles="Data Analyst, BI Analyst, Junior Data Scientist, Analytics Engineer",
        locations="US",
        min_salary=80000,
        seniority_range=(0, 5),
        years_range=(0, 2),
        remote_scope="within_allowed_location",
        exclude_contract=True,
        require_sponsorship=False,
        min_company_size=0,
        dealbreakers="unpaid",
    ),
    "Priya": dict(
        background="Senior Software Engineer, 7 years in fintech. Wants to move into ML/AI infrastructure.",
        skills="Java, Python, Kubernetes, microservices, Kafka, Spark, some TensorFlow. AWS certified.",
        target_roles="ML Platform Engineer, MLOps Engineer, Senior ML Engineer",
        locations="NYC, New York, New York City",
        min_salary=200000,
        seniority_range=(2, 5),
        years_range=(0, 15),
        remote_scope="can_bypass_location",
        exclude_contract=False,
        require_sponsorship=False,
        min_company_size=100,
        dealbreakers="",
    ),
    "Kenji": dict(
        background="MS Computer Science student, graduating. OPT visa—needs H-1B sponsorship within 1 year.",
        skills="Python, C++, deep learning (PyTorch), NLP, computer vision. Published research.",
        target_roles="Research Scientist, ML Engineer, Applied Scientist, AI Engineer",
        locations="US",
        min_salary=120000,
        seniority_range=(0, 5),
        years_range=(0, 15),
        remote_scope="exclude_remote",
        exclude_contract=True,
        require_sponsorship=True,
        min_company_size=0,
        dealbreakers="",
    ),
}


def apply_preset():
    values = PRESETS.get(st.session_state.preset_select)
    if not values:
        return
    st.session_state.f_background = values["background"]
    st.session_state.f_target_roles = values["target_roles"]
    st.session_state.f_skills = values["skills"]
    st.session_state.f_locations = values["locations"]
    st.session_state.f_min_salary = values["min_salary"]
    st.session_state.f_seniority_range_idx = values["seniority_range"]
    st.session_state.f_years_range = values["years_range"]
    st.session_state.f_remote_scope = values.get("remote_scope", "within_allowed_location")
    st.session_state.f_exclude_contract = values["exclude_contract"]
    st.session_state.f_require_sponsorship = values["require_sponsorship"]
    st.session_state.f_min_company_size = values["min_company_size"]
    st.session_state.f_dealbreakers = values["dealbreakers"]


if "preset_select" not in st.session_state:
    st.session_state.preset_select = "Custom"
    st.session_state.f_background = ""
    st.session_state.f_target_roles = ""
    st.session_state.f_skills = ""
    st.session_state.f_locations = ""
    st.session_state.f_min_salary = 0
    st.session_state.f_seniority_range_idx = (0, 5)
    st.session_state.f_years_range = (0, 15)
    st.session_state.f_remote_scope = "can_bypass_location"
    st.session_state.f_exclude_contract = False
    st.session_state.f_require_sponsorship = False
    st.session_state.f_min_company_size = 0
    st.session_state.f_dealbreakers = ""

tab_match, tab_analytics, tab_resume = st.tabs(["Matches", "Market Analytics", "Resume Builder"])

with tab_match:
    with st.sidebar:
        st.header("Candidate Profile")
        st.selectbox(
            "Preset",
            ["Custom", "Aisha", "Marcus", "Priya", "Kenji"],
            key="preset_select",
            on_change=apply_preset,
        )
        uploaded_resume = st.file_uploader("Upload resume", type=["pdf", "txt", "md", "docx"])
        use_llm_parse = st.checkbox(
            "Use LLM to parse resume", value=llm.available(),
            disabled=not llm.available(),
            help="DeepSeek structured parsing (more accurate). Uncheck for rules-only; "
                 "disabled when no API key is set.")
        parsed_resume = ""
        if uploaded_resume is not None:
            data = uploaded_resume.getvalue()
            parsed_resume, rp = cached_resume(uploaded_resume.name, data, use_llm_parse)
            st.session_state.resume_struct = rp
            if parsed_resume:
                # Auto-fill the form ONCE per new (file, llm-mode); later reruns keep
                # any manual edits the user made.
                rid = (uploaded_resume.name, len(data), use_llm_parse)
                if st.session_state.get("resume_applied_id") != rid:
                    fill_form_from_resume(rp)
                    st.session_state.resume_applied_id = rid
                st.caption(
                    f"Parsed {len(parsed_resume):,} chars · {len(rp.skills)} skills · "
                    f"~{rp.total_years:.0f}y · {rp.inferred_seniority}"
                    + (" · LLM" if (use_llm_parse and llm.available()) else " · rules")
                    + " · form auto-filled")
                with st.expander("Parsed resume details"):
                    st.write("**Latest title:**", rp.latest_title or "—")
                    st.write("**Target role:**", rp.target_role or "(inferred from title)")
                    st.write("**Skills:**", ", ".join(rp.skills) or "—")
                    st.write("**Detected accomplishment lines:**", len(rp.bullets))
                    st.caption("Long lines in your experience section, used to "
                               "re-order bullets by relevance.")
                    if rp.llm_debug:
                        st.markdown("**LLM parse — input / output**")
                        st.caption(f"model={rp.llm_debug.get('model')}"
                                   + (f" · error={rp.llm_debug['error']}"
                                      if rp.llm_debug.get("error") else ""))
                        st.code(rp.llm_debug.get("prompt", ""), language="text")
                        st.code(rp.llm_debug.get("raw_output", ""), language="json")
            else:
                st.warning("Could not extract text (scanned image PDF?). Paste text below.")
        resume_text = st.text_area(
            "Resume text",
            value=parsed_resume,
            height=120,
            help="Upload a PDF/DOCX/TXT resume or paste text directly.",
        )
        background = st.text_area("Background", height=80, key="f_background")
        target_roles = st.text_input("Target roles", key="f_target_roles")
        skills = st.text_input("Known skills", key="f_skills")
        locations = st.text_input("Allowed locations", key="f_locations")
        remote_scope = st.radio(
            "Remote location rule",
            ["within_allowed_location", "can_bypass_location", "exclude_remote"],
            format_func=lambda value: {
                "within_allowed_location": "Remote must stay within allowed locations",
                "can_bypass_location": "Remote can be outside allowed locations",
                "exclude_remote": "Do not include remote jobs",
            }[value],
            key="f_remote_scope",
        )
        min_salary = st.number_input("Minimum salary", 0, 400000, step=10000, key="f_min_salary")
        seniority_options = list(config.SENIORITY_ORDER)
        seniority_range_idx = st.slider(
            "Allowed seniority range",
            0,
            len(seniority_options) - 1,
            key="f_seniority_range_idx",
        )
        min_seniority = seniority_options[seniority_range_idx[0]]
        max_seniority = seniority_options[seniority_range_idx[1]]
        st.caption(f"Selected seniority: {min_seniority} → {max_seniority}")
        min_years, max_years = st.slider(
            "Allowed required years range",
            0,
            15,
            key="f_years_range",
        )
        exclude_contract = st.checkbox("Exclude contract/temp/internship", key="f_exclude_contract")
        require_sponsorship = st.checkbox("Require H-1B sponsorship", key="f_require_sponsorship")
        min_company_size = st.number_input("Minimum company size", 0, 500000, step=50, key="f_min_company_size")
        dealbreakers = st.text_input("Dealbreaker keywords", key="f_dealbreakers")
        run = st.button("Find matches", type="primary")

    profile = CandidateProfile.from_form(
        resume_text, uploaded_resume is not None and bool(parsed_resume), background,
        target_roles, skills, locations, min_salary,
        max_seniority, min_seniority, min_years, max_years,
        remote_scope == "can_bypass_location", remote_scope == "exclude_remote", exclude_contract,
        require_sponsorship, min_company_size, dealbreakers,
    )

    if run or "results" in st.session_state:
        if run:
            st.session_state.results = ranker.rank(profile, st.session_state.feedback.weights, k=10)
            st.session_state.match_stats = ranker.last_stats
            st.session_state.profile = profile
        results = st.session_state.results
        stats = st.session_state.get("match_stats", {})
        if stats:
            st.caption(
                f"**Pipeline:** {stats['total_jobs']:,} jobs → ANN retrieved "
                f"{stats['retrieved']:,} candidates → hard filters dropped "
                f"{stats['rejected']:,}, kept {stats['passed']:,} → ranked, showing top "
                f"{min(10, stats['passed'])}.")
        st.write("Current weights:", st.session_state.feedback.as_dict())
        if not results:
            st.warning("No jobs passed the hard filters. Relax one constraint.")
        for index, job in enumerate(results, 1):
            with st.container(border=True):
                left, right = st.columns([5, 2])
                with left:
                    st.markdown(f"### #{index} {job['title']} — {job['company']}")
                    salary = "n/a" if pd.isna(job.get("salary_max")) else f"${int(job['salary_max']):,}"
                    remote = "Remote" if int(job.get("remote", 0)) else "On-site/hybrid"
                    location = ", ".join(part for part in [str(job.get("city", "")), str(job.get("country", "")), remote] if part)
                    st.write(f"{location} | {salary} | {job['seniority']} | {job['min_years']}y | {job['contract_type']}")
                    st.caption(f"score={job['score']} | company size={int(job['company_size']):,} | H-1B={'yes' if int(job['sponsor_h1b']) else 'no'}")
                    with st.expander("Why ranked here?"):
                        for why in job["why"]:
                            st.write("- " + why)
                        st.write(job["description"])
                    with st.expander("🔬 Match trace (every stage)"):
                        st.markdown("**① Query embedding**")
                        st.caption(f"encoder: {stats.get('encoder', '?')}")
                        st.code(stats.get("query", ""), language="text")
                        st.markdown("**② ANN retrieval**")
                        st.caption(f"index: {stats.get('index', '?')} · this job retrieved at "
                                   f"rank #{job.get('retrieval_rank', '?')} of "
                                   f"{stats.get('retrieved', '?')} · raw semantic cosine = "
                                   f"{job.get('semantic', '?')}")
                        st.markdown("**③ Hard filters** (dealbreakers)")
                        for chk in job.get("filter_trace", []):
                            st.write(("✅ " if chk["ok"] else "❌ ") + chk["check"])
                        st.markdown("**④ Re-rank scoring** (weighted features)")
                        fd = pd.DataFrame(job.get("feature_detail", []))
                        if not fd.empty:
                            fd = fd.sort_values("contribution", ascending=False)
                            st.table(fd.set_index("feature"))
                        st.caption(f"final score = Σ(value × weight) = {job['score']}")
                with right:
                    if st.button("Accept", key=f"accept-{job['job_id']}"):
                        st.session_state.accepted.append(job["features"])
                        learned = st.session_state.feedback.update_pairwise(st.session_state.accepted, st.session_state.rejected)
                        st.toast("Weights updated." if learned else "Need at least one reject/skip too.")
                    if st.button("Skip / Reject", key=f"reject-{job['job_id']}"):
                        st.session_state.rejected.append(job["features"])
                        learned = st.session_state.feedback.update_pairwise(st.session_state.accepted, st.session_state.rejected)
                        st.toast("Weights updated." if learned else "Need at least one accepted job too.")
                    if st.button("Generate Resume", key=f"resume-{job['job_id']}"):
                        st.session_state.selected_job = job
                        st.session_state.selected_profile = st.session_state.profile
                        st.session_state.selected_resume_struct = st.session_state.resume_struct

        download = pd.DataFrame(results).drop(
            columns=["features", "why", "feature_detail"], errors="ignore")
        st.download_button("Download top jobs CSV", download.to_csv(index=False), "jobpilot_codex_top_jobs.csv")

with tab_analytics:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top Skills")
        st.bar_chart(analytics.top_skills(jobs).set_index("skill"))
        st.subheader("Demand by Country")
        st.bar_chart(analytics.demand_by_location(jobs).set_index("country"))
    with col2:
        st.subheader("Salary Distribution")
        st.bar_chart(analytics.salary_distribution(jobs).set_index("bucket"))
        st.subheader("Seniority Mix")
        st.bar_chart(analytics.seniority_mix(jobs).set_index("seniority"))

with tab_resume:
    st.subheader("Tailored Resume")
    if st.session_state.selected_job is None:
        st.info("Select `Generate Resume` from a matched job.")
    else:
        rp = st.session_state.selected_resume_struct
        cand = st.session_state.selected_profile
        if rp is None or rp.is_empty():
            rp = ResumeProfile(
                raw_text=cand.resume_text, skills=list(cand.skill_set()),
                bullets=[l.strip() for l in cand.resume_text.split("\n") if len(l.strip()) >= 35])

        job = st.session_state.selected_job
        prov = llm.provider_name()
        _DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

        # Gap analysis is cheap (no LLM) and drives the metrics + tailoring.
        gaps = gap_analysis(rp.skills or list(cand.skill_set()), job)
        c1, c2, c3 = st.columns(3)
        c1.metric("Skill coverage", f"{int(gaps['coverage'] * 100)}%")
        c2.metric("Matched skills", len(gaps["matched"]))
        c3.metric("Missing skills", len(gaps["missing"]))
        if gaps["missing"]:
            st.warning("This job wants but your resume lacks: " + ", ".join(gaps["missing"]))

        intensity = st.radio(
            "Tailoring intensity",
            ["light", "full"],
            format_func=lambda v: {"light": "Light — minimal edits to your original",
                                   "full": "Full — rewrite & reorder for the job"}[v],
            horizontal=True, key="tailor_intensity")
        one_page = st.checkbox(
            "Fit one page", value=False, key="tailor_one_page",
            help="The LLM condenses content (drops least-relevant items) to fit one "
                 "page; the PDF keeps a readable size rather than shrinking everything.")
        col_model, col_think = st.columns(2)
        model_tier = col_model.radio(
            "模型", ["flash", "pro"], horizontal=True, key="model_tier",
            disabled=not llm.available(),
            format_func=lambda v: {"flash": "Flash(快)", "pro": "Pro(强)"}[v],
            help="Flash 更快更省;Pro 质量更高更慢。")
        use_thinking = col_think.checkbox(
            "Thinking 模式", value=False, key="use_thinking",
            disabled=not llm.available(),
            help="开启模型思考(推理更细致但更慢、更耗 token)。关闭时答案直接返回。")
        model = llm.pro_model() if model_tier == "pro" else llm.flash_model()
        memo_key = (job["job_id"], intensity, one_page, model, use_thinking, hash(rp.raw_text))
        if st.session_state.get("tailor_key") != memo_key:
            with st.spinner("Tailoring resume..."):
                st.session_state.tailor_out = tailor_resume(
                    rp, job, cand, intensity=intensity, one_page=one_page,
                    model=model, thinking=use_thinking)
            st.session_state.tailor_key = memo_key
        out = st.session_state.tailor_out
        tier = out["tier"]
        mode = {"llm-full": f"LLM full rewrite ({prov}, grounded in your resume)",
                "llm-light": f"LLM light edit ({prov}, original kept close)",
                "llm-draft": f"LLM draft from your form fields ({prov}) — no resume uploaded",
                "profile-template": "Template from your form fields — no resume uploaded",
                "light": "Light edit — original kept verbatim + targeted objective",
                "deterministic": "Deterministic re-order of your real bullets"}.get(tier, tier)
        llm_note = f"LLM ready ({prov})" if llm.available() else "no LLM key — deterministic only"
        st.caption(f"Mode: {mode}  ·  {llm_note}")
        for warn in out.get("warnings", []):
            st.error("⚠ " + warn)
        with st.expander("What changed (change log)"):
            for change in out["change_log"]:
                st.write("- " + change)
        dbg = out.get("llm_debug")
        if dbg:
            with st.expander("🔎 LLM input / output (debug)"):
                st.caption(f"model={dbg.get('model')} · max_tokens={dbg.get('max_tokens')}"
                           + (f" · error={dbg['error']}" if dbg.get("error") else ""))
                st.markdown("**System prompt**")
                st.code(dbg.get("system", ""), language="text")
                st.markdown("**User prompt (input sent to the LLM)**")
                st.code(dbg.get("prompt", ""), language="text")
                st.markdown("**Raw LLM output**")
                st.code(dbg.get("raw_output", ""), language="json")
        st.text_area("Editable tailored resume", out["markdown"], height=440)
        col_md, col_pdf, col_doc = st.columns(3)
        col_md.download_button("Download (.md)", out["markdown"], "tailored_resume.md")
        try:
            col_pdf.download_button(
                "Download (PDF)", markdown_to_pdf(out["markdown"], one_page=one_page),
                "tailored_resume.pdf", mime="application/pdf")
        except Exception as exc:
            col_pdf.caption(f"PDF unavailable: {exc}")
        try:
            col_doc.download_button(
                "Download (Word)", markdown_to_docx(out["markdown"], one_page=one_page),
                "tailored_resume.docx", mime=_DOCX_MIME)
        except Exception as exc:
            col_doc.caption(f"Word unavailable: {exc}")

        st.divider()
        st.subheader("Cover Letter")
        if st.checkbox("Generate a tailored cover letter for this job", key="gen_cover"):
            cover_memo = (job["job_id"], hash(rp.raw_text))
            if st.session_state.get("cover_key") != cover_memo:
                with st.spinner("Writing cover letter..."):
                    st.session_state.cover_out = cover_letter(rp, job, cand)
                st.session_state.cover_key = cover_memo
            cout = st.session_state.cover_out
            cmode = {"llm": f"LLM ({prov}, grounded in your resume)",
                     "deterministic": "Template (no LLM key — fabrication-free)"}.get(
                         cout["tier"], cout["tier"])
            st.caption(f"Mode: {cmode}")
            for warn in cout.get("warnings", []):
                st.error("⚠ " + warn)
            with st.expander("What it emphasized"):
                for change in cout["change_log"]:
                    st.write("- " + change)
            cover_md = st.text_area("Editable cover letter", cout["markdown"], height=360)
            cc_md, cc_pdf, cc_doc = st.columns(3)
            cc_md.download_button("Download (.md)", cover_md, "cover_letter.md")
            try:
                cc_pdf.download_button(
                    "Download (PDF)", markdown_to_pdf(cover_md),
                    "cover_letter.pdf", mime="application/pdf")
            except Exception as exc:
                cc_pdf.caption(f"PDF unavailable: {exc}")
            try:
                cc_doc.download_button(
                    "Download (Word)", markdown_to_docx(cover_md),
                    "cover_letter.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            except Exception as exc:
                cc_doc.caption(f"Word unavailable: {exc}")
