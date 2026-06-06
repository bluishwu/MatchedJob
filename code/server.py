"""MatchedJob — Flask + HTMX frontend (replaces the Streamlit app.py).

All the heavy lifting stays in src/ (ranking, FAISS retrieval, feedback learning,
resume tailoring, PDF/Word rendering, analytics). This module is only the web
layer: load the ranker once at startup, then thin routes that call src/ and render
Tailwind/HTMX templates.

Run (dev):     flask --app server run --debug
Run (prod):    gunicorn -w 1 -k gthread --threads 8 -b 0.0.0.0:8501 server:app
"""
from __future__ import annotations

import io
import os
from datetime import timedelta

import numpy as np
import pandas as pd
from flask import (Flask, Response, redirect, render_template, request, session)
from flask_session import Session

from src import analytics, config, llm
from src.data import load_jobs
from src.feedback import FeedbackRanker
from src.profile import CandidateProfile
from src.rank import JobRanker
from src.resume import cover_letter, gap_analysis, tailor_resume
from src.resume_docx import markdown_to_docx
from src.resume_parse import extract_text_from_bytes
from src.resume_pdf import markdown_to_pdf
from src.resume_profile import ResumeProfile, parse_resume

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY", "matchedjob-dev-secret-change-me"),
    SESSION_TYPE="filesystem",
    SESSION_PERMANENT=True,                       # persist across browser restarts
    PERMANENT_SESSION_LIFETIME=timedelta(days=30),
    MAX_CONTENT_LENGTH=12 * 1024 * 1024,          # 12 MB resume uploads
)
Session(app)


@app.before_request
def _make_permanent():
    session.permanent = True

# ---- Heavy artifacts: load ONCE per worker, shared across requests -------------
JOBS = load_jobs()
RANKER = JobRanker(JOBS)
FEATURE_NAMES = list(config.DEFAULT_WEIGHTS)


def _chart(df, label_col, value_col="count"):
    return {"labels": df[label_col].astype(str).tolist(),
            "values": [float(v) for v in df[value_col].tolist()]}


# Batch analytics over the full dataset — static, so compute once at startup.
ANALYTICS = {
    "skills": _chart(analytics.top_skills(JOBS), "skill"),
    "companies": _chart(analytics.top_companies(JOBS), "company"),
    "cities": _chart(analytics.top_cities(JOBS), "city"),
    "location": _chart(analytics.demand_by_location(JOBS), "country"),
    "salary": _chart(analytics.salary_distribution(JOBS), "bucket"),
    "salary_seniority": _chart(analytics.salary_by_seniority(JOBS), "seniority", "salary"),
    "seniority": _chart(analytics.seniority_mix(JOBS), "seniority"),
    "contract": _chart(analytics.contract_mix(JOBS), "contract"),
    "remote": _chart(analytics.remote_share(JOBS), "label"),
    "sponsor": _chart(analytics.sponsorship_share(JOBS), "label"),
    "sources": _chart(analytics.top_sources(JOBS), "source"),
}
HEADLINE = analytics.headline(JOBS)


def default_weights() -> list[float]:
    return [config.DEFAULT_WEIGHTS[name] for name in FEATURE_NAMES]


# ---- Test personas (the four from the brief) -----------------------------------
PRESETS = {
    "Aisha": dict(
        background="Data Analyst, 3 years at a mid-size retail company. Wants to pivot to ML Engineering.",
        skills="Python, SQL, pandas, scikit-learn, basic PyTorch. No production ML experience.",
        target_roles="ML Engineer, Applied Scientist, Data Scientist (ML-focused)",
        locations="San Francisco, San Jose, Oakland, Palo Alto, Mountain View, Santa Clara, Sunnyvale, Fremont, Berkeley, Redwood City, Menlo Park, Cupertino, Milpitas, South San Francisco, San Mateo, Foster City, Bay Area",
        min_salary=140000, min_seniority="intern", max_seniority="mid",
        min_years=0, max_years=4, remote_scope="can_bypass_location",
        exclude_contract=False, require_sponsorship=False, min_company_size=0,
        dealbreakers="defence, defense, military, Lockheed, Raytheon"),
    "Marcus": dict(
        background="Recent MSBA graduate, UC Davis. No full-time experience. 2 analytics internships.",
        skills="Python, R, SQL, Tableau, PySpark, basic NLP.",
        target_roles="Data Analyst, BI Analyst, Junior Data Scientist, Analytics Engineer",
        locations="US", min_salary=80000, min_seniority="intern", max_seniority="principal",
        min_years=0, max_years=2, remote_scope="within_allowed_location",
        exclude_contract=True, require_sponsorship=False, min_company_size=0,
        dealbreakers="unpaid"),
    "Priya": dict(
        background="Senior Software Engineer, 7 years in fintech. Wants to move into ML/AI infrastructure.",
        skills="Java, Python, Kubernetes, microservices, Kafka, Spark, some TensorFlow. AWS certified.",
        target_roles="ML Platform Engineer, MLOps Engineer, Senior ML Engineer",
        locations="NYC, New York, New York City", min_salary=200000,
        min_seniority="mid", max_seniority="principal", min_years=0, max_years=15,
        remote_scope="can_bypass_location", exclude_contract=False,
        require_sponsorship=False, min_company_size=100, dealbreakers=""),
    "Kenji": dict(
        background="MS Computer Science student, graduating. OPT visa—needs H-1B sponsorship within 1 year.",
        skills="Python, C++, deep learning (PyTorch), NLP, computer vision. Published research.",
        target_roles="Research Scientist, ML Engineer, Applied Scientist, AI Engineer",
        locations="US", min_salary=120000, min_seniority="intern", max_seniority="principal",
        min_years=0, max_years=15, remote_scope="exclude_remote",
        exclude_contract=True, require_sponsorship=True, min_company_size=0,
        dealbreakers=""),
}

SENIORITY = list(config.SENIORITY_ORDER)


# ---- Jinja filters (NaN-safe formatting) ---------------------------------------
@app.template_filter("money")
def _money(v):
    try:
        if v is None or (isinstance(v, float) and v != v):
            return "—"
        return "${:,}".format(int(float(v)))
    except (TypeError, ValueError):
        return "—"


@app.template_filter("s")
def _s(v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return str(v)


# ---- Helpers -------------------------------------------------------------------
def _profile_from_form(f) -> CandidateProfile:
    remote_scope = f.get("remote_scope", "within_allowed_location")
    profile = CandidateProfile.from_form(
        f.get("resume_text", ""), bool(f.get("resume_text", "").strip()),
        f.get("background", ""), f.get("target_roles", ""), f.get("skills", ""),
        f.get("locations", ""), int(f.get("min_salary") or 0),
        f.get("max_seniority", "principal"), f.get("min_seniority", "intern"),
        int(f.get("min_years") or 0), int(f.get("max_years") or 99),
        remote_scope == "can_bypass_location", remote_scope == "exclude_remote",
        bool(f.get("exclude_contract")), bool(f.get("require_sponsorship")),
        int(f.get("min_company_size") or 0), f.get("dealbreakers", ""))
    profile.name = (f.get("candidate_name") or "").strip()   # known for personas
    return profile


def _slim(result: dict) -> dict:
    """Only what we need later (feedback lookup + CSV); drops heavy trace fields."""
    keep = ("job_id", "title", "company", "city", "country", "remote",
            "salary_min", "salary_max", "seniority", "min_years", "contract_type",
            "score", "company_size", "sponsor_h1b", "features", "url",
            "description", "required_skills")
    return {k: result.get(k) for k in keep}


def _feedback_state() -> dict:
    return session.setdefault("feedback", {})


def _feedback_vectors() -> tuple[list[list[float]], list[list[float]]]:
    accepted, rejected = [], []
    for item in _feedback_state().values():
        feat = item.get("features")
        if not feat:
            continue
        if item.get("action") == "accept":
            accepted.append(feat)
        elif item.get("action") == "reject":
            rejected.append(feat)
    return accepted, rejected


def _feedback_tally() -> dict:
    counts = {"accept": 0, "reject": 0, "skip": 0}
    for item in _feedback_state().values():
        a = item.get("action")
        if a in counts:
            counts[a] += 1
    return counts


def _excluded_job_ids() -> set[str]:
    return {jid for jid, item in _feedback_state().items()
            if item.get("action") in {"reject", "skip"}}


def _rank_visible(profile: CandidateProfile, k: int = 10) -> list[dict]:
    excluded = _excluded_job_ids()
    fetch_k = min(len(JOBS), k + len(excluded) + 20)
    ranked = RANKER.rank(profile, np.array(session.get("weights", default_weights())), k=fetch_k)
    return [row for row in ranked if row.get("job_id") not in excluded][:k]


def _render_results(results, stats):
    weights = dict(zip(FEATURE_NAMES, np.round(session.get("weights", default_weights()), 3)))
    tally = _feedback_tally()
    return render_template("_results.html", results=results, stats=stats,
                           weights=weights, feedback=_feedback_state(),
                           tally=tally, adapted=bool(tally["accept"] and tally["reject"]))


# ---- Debug mode (reveals matching + LLM logs, like the Streamlit version) -------
@app.context_processor
def _inject_debug():
    return {"debug": session.get("debug", False)}


@app.route("/toggle-debug")
def toggle_debug():
    if session.get("debug"):
        session["debug"] = False
    elif request.args.get("pw") == "112233":
        session["debug"] = True
    return redirect(request.referrer or "/")


@app.route("/reset")
def reset():
    debug = session.get("debug", False)   # keep the dev toggle, wipe everything else
    session.clear()
    session["debug"] = debug
    return redirect("/")


# ---- Routes --------------------------------------------------------------------
@app.route("/")
def index():
    form = session.get("form", {})
    results_html = None
    if session.get("results") and form:   # restore the last search on reload / navigation
        profile = _profile_from_form(form)
        results = _rank_visible(profile, k=10)
        session["results"] = [_slim(r) for r in results]
        results_html = _render_results(results, RANKER.last_stats)
    return render_template("index.html", presets=PRESETS, seniority=SENIORITY,
                           llm_ready=llm.available(), total_jobs=len(JOBS), form=form,
                           resume_text=session.get("resume_text", ""),
                           filename=session.get("resume_filename", ""),
                           results_html=results_html)


@app.route("/match", methods=["POST"])
def match():
    form = request.form.to_dict()
    upload = request.files.get("resume_file")
    if upload and upload.filename:
        session["resume_filename"] = upload.filename
        extracted = extract_text_from_bytes(upload.filename, upload.read())
        if extracted.strip():
            form["resume_text"] = extracted
    session["form"] = form
    session["resume_text"] = form.get("resume_text", "")   # carried to /resume
    session.pop("resume_struct", None)                      # new resume → drop stale parse
    if not session["resume_text"]:
        session["resume_filename"] = ""                     # no resume in play → clear filename
    profile = _profile_from_form(form)
    session["feedback"] = {}
    session["weights"] = default_weights()

    results = _rank_visible(profile, k=10)
    session["results"] = [_slim(r) for r in results]
    return _render_results(results, RANKER.last_stats)


@app.route("/parse-resume", methods=["POST"])
def parse_resume_route():
    """On resume upload: extract + rules-parse (instant, no network) and return
    JSON the form auto-fills with, mirroring the old Streamlit behaviour."""
    upload = request.files.get("resume_file")
    if not upload or not upload.filename:
        return {"ok": False}
    text = extract_text_from_bytes(upload.filename, upload.read())
    if not text.strip():
        return {"ok": False, "info": "Couldn't extract text (scanned PDF?) — paste it instead."}
    rp = parse_resume(text, use_llm=llm.available())   # LLM when a key is set, like the Streamlit version
    session["resume_text"] = text
    session["resume_struct"] = rp
    yrs = int(rp.total_years)
    si = config.SENIORITY_ORDER.get(rp.inferred_seniority, 2)
    return {
        "ok": True,
        "text": text,   # the pure extracted text — shown in the box and embedded into the query
        "target_roles": rp.target_role or rp.latest_title or "",
        "skills": ", ".join(rp.skills),
        "background": rp.summary or "",
        "min_years": 0,
        "max_years": max(2, min(15, yrs + 2)),
        "min_seniority": "intern",
        "max_seniority": SENIORITY[min(5, si + 1)],
        "info": "Parsed {:,} chars · {} skills · ~{}y · {}".format(
            len(text), len(rp.skills), yrs, rp.inferred_seniority),
    }


@app.route("/feedback", methods=["POST"])
def feedback():
    job_id = request.form.get("job_id")
    action = request.form.get("action")
    if action not in {"accept", "reject", "skip"}:
        return Response("Invalid feedback action.", status=400)
    job = next((r for r in session.get("results", []) if r["job_id"] == job_id), None)
    if job is not None:
        state = _feedback_state()
        if job_id not in state:
            state[job_id] = {"action": action, "features": job.get("features")}
            session["feedback"] = state
            if action in {"accept", "reject"}:
                ranker = FeedbackRanker()
                ranker.weights = np.array(session.get("weights", default_weights()))
                accepted, rejected = _feedback_vectors()
                ranker.update_pairwise(accepted, rejected)
                session["weights"] = ranker.weights.tolist()

    profile = _profile_from_form(session.get("form", {}))
    results = _rank_visible(profile, k=10)
    session["results"] = [_slim(r) for r in results]
    return _render_results(results, RANKER.last_stats)


@app.route("/download/top-jobs.csv")
def download_csv():
    rows = session.get("results", [])
    if not rows:
        return Response("No matches yet — run a search first.", status=400)
    df = pd.DataFrame(rows)[["title", "company", "city", "country", "remote",
                             "salary_min", "salary_max", "seniority", "min_years",
                             "contract_type", "company_size", "sponsor_h1b",
                             "required_skills", "score", "url", "description"]]
    return Response(df.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=matchedjob_top_jobs.csv"})


def _selected_job():
    jid = session.get("selected_job_id")
    return next((r for r in session.get("results", []) if r["job_id"] == jid), None)


def _pick_model():
    return llm.pro_model() if request.form.get("model_tier") == "pro" else llm.flash_model()


@app.route("/resume")
def resume_page():
    jid = request.args.get("job")
    if jid:
        session["selected_job_id"] = jid
    job = _selected_job()
    out, meta = session.get("tailor_out"), session.get("tailor_meta", {})
    if not (job and out and meta.get("job_id") == job["job_id"]):
        out = None      # only restore a tailored result if it's for THIS job
    return render_template("resume.html", job=job,
                           llm_ready=llm.available(), provider=llm.provider_name(),
                           resume_text=session.get("resume_text", ""),
                           filename=session.get("resume_filename", ""),
                           tailor_out=out, one_page=meta.get("one_page", False))


@app.route("/resume/tailor", methods=["POST"])
def resume_tailor():
    job = _selected_job()
    if job is None:
        return Response("Pick a job from Matches first.", status=400)
    text = ""
    upload = request.files.get("resume_file")
    if upload and upload.filename:
        session["resume_filename"] = upload.filename
        text = extract_text_from_bytes(upload.filename, upload.read())
    if not text.strip():
        text = request.form.get("resume_text", "")
    use_llm = bool(request.form.get("use_llm"))
    resume = parse_resume(text, use_llm=use_llm) if text.strip() else ResumeProfile()
    session["resume_struct"] = resume
    session["resume_text"] = text

    intensity = request.form.get("intensity", "full")
    one_page = bool(request.form.get("one_page"))
    out = tailor_resume(resume, job,
                        _profile_from_form(session.get("form", {})),
                        intensity=intensity, one_page=one_page,
                        model=_pick_model(), thinking=bool(request.form.get("thinking")))
    session["tailor_out"] = out
    session["tailor_meta"] = {"job_id": job["job_id"], "one_page": one_page}
    return render_template("_resume_result.html", out=out, job=job,
                           one_page=one_page, provider=llm.provider_name())


@app.route("/resume/cover-letter", methods=["POST"])
def resume_cover():
    job = _selected_job()
    if job is None:
        return Response("Pick a job from Matches first.", status=400)
    text = ""
    upload = request.files.get("resume_file")
    if upload and upload.filename:
        session["resume_filename"] = upload.filename
        text = extract_text_from_bytes(upload.filename, upload.read())
    if not text.strip():
        text = request.form.get("resume_text", "")
    use_llm = bool(request.form.get("use_llm"))
    resume = parse_resume(text, use_llm=use_llm) if text.strip() else ResumeProfile()
    session["resume_struct"] = resume
    session["resume_text"] = text
    out = cover_letter(resume, job, _profile_from_form(session.get("form", {})))
    return render_template("_cover_letter.html", out=out, provider=llm.provider_name())


@app.route("/resume/download/<fmt>", methods=["POST"])
def resume_download(fmt):
    md = request.form.get("markdown", "")
    one_page = bool(request.form.get("one_page"))
    name = request.form.get("name", "tailored_resume")
    if fmt == "md":
        body, mime = md.encode("utf-8"), "text/markdown"
    elif fmt == "pdf":
        body, mime = markdown_to_pdf(md, one_page=one_page), "application/pdf"
    elif fmt == "docx":
        body, mime = markdown_to_docx(md, one_page=one_page), DOCX_MIME
    else:
        return Response("bad format", status=400)
    ext = "md" if fmt == "md" else fmt
    return Response(body, mimetype=mime,
                    headers={"Content-Disposition": f"attachment; filename={name}.{ext}"})


@app.route("/analytics")
def analytics_page():
    return render_template("analytics.html", data=ANALYTICS, head=HEADLINE, total_jobs=len(JOBS))


@app.route("/healthz")
def healthz():
    return {"ok": True, "jobs": len(JOBS)}


if __name__ == "__main__":
    # debug=True keeps the interactive debugger + friendly error pages, but its
    # auto-reloader watches every imported module. Sentence-BERT pulls in
    # torch/transformers, whose lazy imports make the Windows watchdog observer
    # fire endless "Detected change" restarts, so the server never stays up.
    # Disable the reloader by default; set FLASK_RELOAD=1 to opt back in (you
    # then restart manually after editing code: Ctrl+C and rerun).
    use_reloader = os.environ.get("FLASK_RELOAD") == "1"
    app.run(host="127.0.0.1", port=8501, debug=True, use_reloader=use_reloader)
