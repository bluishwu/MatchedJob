"""Resume tailoring — produces an actually rewritten resume, not a checklist.

Two tiers:
  * Tier B (LLM key present): rewrites the resume for the target job, grounded
    strictly in the uploaded resume's facts (no fabrication).
  * Tier A (always): deterministically RE-ORDERS the candidate's real bullets by
    relevance to the job, writes a targeted summary, and ATS-orders skills.

Both tiers return the same dict shape, plus a gap analysis (skills the job wants
that the resume lacks) so the user gets honest, useful guidance.
"""
from __future__ import annotations

import re

from . import llm
from .profile import CandidateProfile
from .resume_profile import ResumeProfile
from .skills import extract_skills
from .text import tokenize


# ----------------------------------------------------------------- gap analysis
def _job_skills(job: dict) -> list[str]:
    text = f"{job.get('required_skills', '')} , {job.get('description', '')}"
    declared = extract_skills(str(job.get("required_skills", "")))
    inferred = extract_skills(text)
    return list(dict.fromkeys(declared + inferred))


def gap_analysis(resume_skills: list[str], job: dict) -> dict:
    job_skills = _job_skills(job)
    have = {s.lower() for s in resume_skills}
    matched = [s for s in job_skills if s in have]
    missing = [s for s in job_skills if s not in have]
    coverage = len(matched) / max(1, len(job_skills))
    return {"matched": matched, "missing": missing,
            "coverage": round(coverage, 2), "job_skills": job_skills}


# ----------------------------------------------------------------- Tier A (det.)
def _jd_terms(job: dict) -> list[str]:
    terms = tokenize(f"{job.get('title', '')} {job.get('required_skills', '')}")
    return [t for t in terms if len(t) > 2]


def _score_bullet(bullet: str, job_skills: set[str], jd_terms: list[str]) -> int:
    b = bullet.lower()
    return 2 * sum(1 for s in job_skills if s in b) + sum(1 for t in jd_terms if t in b)


def tailor_deterministic(resume: ResumeProfile, job: dict, candidate: CandidateProfile,
                         gaps: dict) -> dict:
    title = job.get("title", "Target Role")
    company = job.get("company", "Target Company")
    job_skills = set(gaps["job_skills"])
    jd_terms = _jd_terms(job)

    bullets = resume.bullets or []
    scored = sorted(((b, _score_bullet(b, job_skills, jd_terms)) for b in bullets),
                    key=lambda x: -x[1])
    relevant = [b for b, s in scored if s > 0]
    others = [b for b, s in scored if s <= 0]
    reordered = relevant + others

    skills_ordered = gaps["matched"] + [s for s in resume.skills if s not in gaps["matched"]]
    summary = (f"{resume.inferred_seniority.title()} candidate targeting {title} at "
               f"{company}. {resume.total_years:.0f}+ years; strengths in "
               f"{', '.join(skills_ordered[:6]) or candidate.skills}.")

    change_log = [
        f"Re-ordered {len(relevant)} of {len(bullets)} resume bullets to surface "
        f"evidence relevant to '{title}' first.",
        f"Skills section re-sequenced to lead with the {len(gaps['matched'])} skills "
        f"this job requires that you already have.",
        "Summary rewritten to target this specific role and company.",
        "No content invented — all bullets are taken verbatim from your resume.",
    ]
    if gaps["missing"]:
        change_log.append("Added an honest gap note for required skills not in your resume.")

    md = [f"# {resume.name or 'Candidate'}"]
    if resume.email:
        md.append(resume.email)
    md += [
        "", f"## Target: {title} — {company}",
        "", "## Summary", summary,
        "", "## Skills", ", ".join(skills_ordered) or candidate.skills,
        "", "## Most Relevant Experience",
    ]
    md += [f"- {b}" for b in (reordered[:10] or ["(No bullet lines detected in the uploaded resume.)"])]
    if resume.education:
        md += ["", "## Education", *[f"- {e}" for e in resume.education]]
    md += ["", "## Fit & Gaps",
           f"- Covered {int(gaps['coverage']*100)}% of this job's skills: "
           f"{', '.join(gaps['matched']) or 'none detected'}.",
           f"- Missing (consider honest framing / upskilling): "
           f"{', '.join(gaps['missing']) or 'none'}."]
    return {"tier": "deterministic", "markdown": "\n".join(md),
            "change_log": change_log, "gaps": gaps, "warnings": [], "llm_debug": None}


# ----------------------------------------------------------------- Tier B (LLM)
_SYSTEM = ("You are an expert resume editor. Rewrite resumes to target a specific "
           "job, grounded STRICTLY in the candidate's real resume. You may reorder, "
           "rephrase, and emphasize, and mirror job keywords ONLY when truthful. "
           "Never invent employers, titles, degrees, dates, metrics, or tools.")

# Generalizable resume-structuring guidance (full-rewrite + from-form draft).
_STRUCTURE_RULES = (
    "- Order sections to sell the candidate for THIS role: if they are a new graduate "
    "or have little full-time experience, put Education BEFORE Experience; if they have "
    "publications or research, add a Publications section near the top.\n"
    "- Frame skills toward the target role — present infrastructure tools (Kafka, Spark, "
    "Kubernetes) as ML-platform / MLOps strengths when the target is ML infrastructure, "
    "not generic backend.\n"
    "- Emphasise the skills the target role needs and de-emphasise unrelated prior duties "
    "(e.g. lead with Python/ML, not reporting/Excel)."
)

_FULL_RULES = ("""- Lead with the experience most relevant to the job; you may reorder and rephrase bullets.
- Keep it ATS-friendly and concise (one page).
""" + _STRUCTURE_RULES)
_LIGHT_RULES = """- Make MINIMAL edits. Keep almost all wording, bullets, and section order IDENTICAL to the original.
- Only: tweak the summary/objective to name the target role, and weave in truthful keywords. Move at most 2-3 bullets up.
- The result should read like the original resume with light touch-ups, NOT a rewrite."""

# The renderer READS these markers — it does not guess structure. The model must
# label every element explicitly so headings/bullets come out right every time.
_FORMAT_RULES = """STRUCTURE — label every element with explicit markdown so it renders correctly:
- Line 1: the candidate's name as "# Full Name". (If the resume opens with a label like "Curriculum Vitae", still put the real name here.)
- Line 2: one contact line if the resume has contacts — email / phone / location / links joined by " | ".
- Start EVERY section with "## " + its name (e.g. "## Summary", "## Experience", "## Skills", "## Education", "## Publications", "## Awards").
- Within a section, put each role/degree header (employer + dates) on its own line, then its achievements as "- " bullet lines beneath it. Nested sub-items use "- " too.
- A line is a heading ONLY if it starts with "## ". Never imply a heading by capitalization or a bare short line.
- Output plain GitHub-flavored markdown: no code fences, no HTML."""

_PROMPT = """Tailor this resume to target the job below. Return ONLY JSON:
{{"summary_line": "<ONE sentence objective/summary targeting this role, grounded in the resume>",
  "resume_markdown": "<tailored resume in markdown>",
  "change_log": ["<short bullet on each change you made>"]}}

Rules:
- Use only facts present in the resume. Do NOT fabricate employers, titles, degrees, dates, metrics, or tools.
- Mirror these job keywords where truthful: {job_skills}.
- The candidate does NOT have these skills — never claim them: {forbidden}.
{mode_rules}

{format_rules}

TARGET JOB: {title} at {company}
JOB DESCRIPTION: {description}

CANDIDATE RESUME:
{resume}
"""


def _ensure_objective(markdown: str, summary_line: str) -> str:
    """Guarantee the objective the LLM claims to add actually appears at the top
    (placed after the name + optional contact line)."""
    summary_line = (summary_line or "").strip()
    if not summary_line:
        return markdown
    if summary_line.lower()[:40] in markdown[:600].lower():
        return markdown  # already present near the top
    lines = markdown.split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():   # skip leading blanks
        i += 1
    insert_at = i + 1                                # after the name line
    j = insert_at
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j < len(lines) and re.search(r"@|https?://|\|", lines[j]):
        insert_at = j + 1                            # after the contact line
    block = ["", f"**Objective:** {summary_line}", ""]
    return "\n".join(lines[:insert_at] + block + lines[insert_at:])


_ONE_PAGE_RULE = ("\n- Condense to fit ONE page: keep the experience most relevant to "
                  "this job, and shorten or DROP the least relevant items/bullets. "
                  "Prioritise by relevance; do not pad. This is a CONTENT choice.")


def tailor_with_llm(resume: ResumeProfile, job: dict, gaps: dict,
                    intensity: str = "full", one_page: bool = False,
                    model: str | None = None, thinking: bool = False) -> dict | None:
    source = resume.raw_text.strip()
    if not source:
        return None
    mode_rules = _LIGHT_RULES if intensity == "light" else _FULL_RULES
    if one_page:
        mode_rules += _ONE_PAGE_RULE
    data = llm.complete_json(
        _PROMPT.format(
            title=job.get("title", ""), company=job.get("company", ""),
            description=str(job.get("description", ""))[:1500],
            job_skills=", ".join(gaps["job_skills"]) or "n/a",
            forbidden=", ".join(gaps["missing"]) or "none",
            mode_rules=mode_rules,
            format_rules=_FORMAT_RULES,
            resume=source[:6000],
        ),
        # thinking spends reasoning tokens before the answer, so give it more room.
        system=_SYSTEM, max_tokens=8000 if thinking else 3000,
        model=model, thinking=thinking,
    )
    if not data or not data.get("resume_markdown"):
        return None
    markdown = _ensure_objective(str(data["resume_markdown"]), data.get("summary_line", ""))
    change_log = data.get("change_log")
    if not isinstance(change_log, list):
        change_log = ["LLM tailoring grounded in the uploaded resume."]
    # Fabrication check: did the rewrite claim a skill the original resume lacked?
    # Exclude terms that are part of the target job TITLE — naming the role you're
    # applying for (e.g. "seeking a Machine Learning Engineer role") is not a claim.
    output_skills = set(extract_skills(markdown))
    original_skills = {s.lower() for s in resume.skills}
    title_skills = set(extract_skills(job.get("title", "")))
    fabricated = [s for s in gaps["missing"]
                  if s in output_skills and s not in original_skills and s not in title_skills]
    warnings = []
    if fabricated:
        warnings.append("Possible fabrication — the draft mentions skills not in your "
                        f"original resume: {', '.join(fabricated)}. Verify or remove before sending.")
    return {"tier": f"llm-{intensity}", "markdown": markdown,
            "change_log": [str(c) for c in change_log][:8], "gaps": gaps,
            "warnings": warnings, "llm_debug": llm.last_call()}


def tailor_light_deterministic(resume: ResumeProfile, job: dict,
                               candidate: CandidateProfile, gaps: dict) -> dict:
    """Minimal-edit mode: keep the original resume verbatim, only prepend a
    targeted objective + relevant-skills line. No LLM, no rewrite."""
    title = job.get("title", "Target Role")
    company = job.get("company", "Target Company")
    matched = ", ".join(gaps["matched"]) or ", ".join(resume.skills[:6])
    objective = (f"**Objective:** Targeting {title} at {company}. "
                 f"Most relevant strengths: {matched}.")
    body = resume.raw_text.strip() or "(No resume text provided.)"
    markdown = f"{objective}\n\n---\n\n{body}"
    change_log = [
        "Minimal-edit mode: your original resume is kept verbatim.",
        f"Added one targeted objective line for '{title}' at the top.",
        f"Surfaced the skills this job shares with your resume: {matched or 'none detected'}.",
    ]
    if gaps["missing"]:
        change_log.append("Flagged missing required skills below (no content invented).")
    return {"tier": "light", "markdown": markdown, "change_log": change_log,
            "gaps": gaps, "warnings": [], "llm_debug": None}


# ------------------------------------------------- generate from form (no upload)
_DRAFT_SYSTEM = ("You draft resumes from a candidate's stated background and skills. "
                 "Use ONLY what they provide. For any specific employer, date, title, "
                 "or metric you were NOT given, write a clear [bracketed placeholder] — "
                 "never invent facts.")
_DRAFT_PROMPT = ("""Draft a clean one-page resume in markdown targeting the job, from the
candidate profile below. Use [placeholders] for any specifics not provided (employers,
dates, metrics) — do not fabricate. Lead with a short objective and a skills section.
Use explicit markdown structure: the candidate's name below as "# Name" on line 1,
"## Section" for every section, and "- " for every bullet. A line is a heading only
if it starts with "## ".
STRUCTURE & EMPHASIS:
""" + _STRUCTURE_RULES + """
Return ONLY JSON: {{"resume_markdown": "<markdown>", "change_log": ["<what you did>"]}}.

TARGET JOB: {title} at {company}
CANDIDATE NAME: {name}
JOB SKILLS: {job_skills}
CANDIDATE TARGET ROLE: {target_roles}
CANDIDATE BACKGROUND: {background}
CANDIDATE SKILLS: {skills}
""")


_RESEARCH_RE = re.compile(r"publish\w*|publication|peer[- ]review|research scientist|\bpapers?\b", re.I)
_NEWGRAD_RE = re.compile(r"new grad|recent\s+[\w]*\s*grad|graduating|no full[- ]?time|entry[- ]level", re.I)


def _reorder_for_profile(markdown: str, signal_text: str) -> str:
    """For form-only profiles (no uploaded resume), nudge section order to the
    convention the personas expect: new grads lead with Education and researchers
    surface Publications — both before Experience. Only reorders sections that
    already exist; never invents content."""
    new_grad, researcher = bool(_NEWGRAD_RE.search(signal_text)), bool(_RESEARCH_RE.search(signal_text))
    if not (new_grad or researcher):
        return markdown
    lines = markdown.split("\n")
    start = next((i for i, l in enumerate(lines) if l.lstrip().startswith("## ")), None)
    if start is None:
        return markdown
    header, sections, cur = lines[:start], [], None
    for l in lines[start:]:
        if l.lstrip().startswith("## "):
            if cur is not None:
                sections.append(cur)
            cur = [l]
        else:
            cur.append(l)
    if cur is not None:
        sections.append(cur)

    def rank(sec):
        t = sec[0].lstrip("# ").strip().lower()
        if any(k in t for k in ("summary", "objective", "profile", "target")):
            return 0
        if researcher and "publication" in t:
            return 1
        if new_grad and "education" in t:
            return 2
        return 3

    sections.sort(key=rank)   # stable → original order preserved within a rank
    return "\n".join(header + [l for sec in sections for l in sec])


def generate_from_profile(candidate: CandidateProfile, job: dict, gaps: dict) -> dict:
    """No uploaded resume: build a draft from the form fields (background/skills)."""
    title = job.get("title", "Target Role")
    company = job.get("company", "Target Company")
    name = candidate.name or "[Your Name]"
    signal = f"{candidate.background} {candidate.target_roles} {candidate.skills}"
    skills = candidate.skills or ", ".join(gaps["matched"]) or "—"
    if llm.available():
        data = llm.complete_json(_DRAFT_PROMPT.format(
            title=title, company=company, name=name,
            job_skills=", ".join(gaps["job_skills"]) or "n/a",
            target_roles=candidate.target_roles or title,
            background=candidate.background or "(not provided)", skills=skills),
            system=_DRAFT_SYSTEM, max_tokens=2500)
        if data and data.get("resume_markdown"):
            cl = data.get("change_log")
            return {"tier": "llm-draft", "markdown": _reorder_for_profile(str(data["resume_markdown"]), signal),
                    "change_log": [str(c) for c in cl][:8] if isinstance(cl, list)
                    else ["Drafted a resume from your form profile."],
                    "gaps": gaps, "warnings": ["Generated from your form fields (no resume "
                    "uploaded). [Placeholders] mark details you should fill in."],
                    "llm_debug": llm.last_call()}
    # deterministic template
    md = [
        f"# {name}",
        f"**Objective:** Targeting {title} at {company}. "
        f"Strengths: {', '.join(gaps['matched']) or skills}.",
        "", "## Summary", candidate.background or "[Add a 1-2 line professional summary]",
        "", "## Skills", skills,
        "", "## Experience",
        "[Add your most relevant role — title, employer, dates]",
        "- [Accomplishment with a metric, mirroring the job's needs]",
        "- [Accomplishment using: " + (", ".join(gaps["job_skills"][:4]) or "relevant skills") + "]",
        "", "## Education", "[Degree, school, year]",
        "", "## Fit & Gaps",
        f"- Skills you have for this job: {', '.join(gaps['matched']) or 'none detected'}.",
        f"- Consider adding: {', '.join(gaps['missing']) or 'none'}.",
    ]
    if _RESEARCH_RE.search(signal):
        md += ["", "## Publications", "- [Add your publications / research output]"]
    return {"tier": "profile-template", "markdown": _reorder_for_profile("\n".join(md), signal),
            "change_log": ["No resume uploaded — drafted a template from your form fields.",
                           "Fill in the [placeholders] with your real experience."],
            "gaps": gaps, "warnings": ["Generated from your form fields (no resume uploaded)."],
            "llm_debug": None}


# ------------------------------------------------------------------ cover letter
_COVER_SYSTEM = ("You are an expert career writer. Write a concise, professional cover "
                 "letter grounded STRICTLY in the candidate's real resume. Mirror job "
                 "keywords ONLY when truthful. Never invent employers, titles, degrees, "
                 "dates, metrics, or tools.")

_COVER_PROMPT = """Write a tailored cover letter for the job below, grounded in the resume.
Return ONLY JSON:
{{"cover_letter_markdown": "<the letter, in markdown>",
  "change_log": ["<short bullet on what you emphasized>"]}}

Rules:
- 2-3 short paragraphs, ~150-200 words total. Specific and professional, no filler.
- First line is the candidate's name as a markdown H1 ("# Name"); the next line is
  their contact info if the resume has any; then a blank line and the greeting
  "Dear Hiring Team,".
- Opening: name the {title} role at {company} with a one-line hook from the
  candidate's real background.
- Body: connect 2-3 of the candidate's REAL experiences/skills to this job's needs.
  Mirror these keywords where truthful: {job_skills}.
- Never claim these skills (the candidate lacks them): {forbidden}.
- Close with enthusiasm and a call to action, then "Sincerely," and the name.

TARGET JOB: {title} at {company}
JOB DESCRIPTION: {description}

CANDIDATE RESUME:
{resume}
"""


def _profile_as_resume(candidate: CandidateProfile) -> str:
    parts = []
    if candidate.name:
        parts.append(candidate.name)
    if candidate.background:
        parts.append(f"Background: {candidate.background}")
    if candidate.target_roles:
        parts.append(f"Target roles: {candidate.target_roles}")
    if candidate.skills:
        parts.append(f"Skills: {candidate.skills}")
    return "\n".join(parts) or "(no resume provided)"


def _period(text: str) -> str:
    """End a sentence with exactly one terminator — company names like 'Co.'
    already end with a period, so we don't want to add a second one."""
    text = text.rstrip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _cover_deterministic(resume: ResumeProfile, job: dict,
                         candidate: CandidateProfile, gaps: dict) -> dict:
    """No-LLM fallback: a clean, fabrication-free template letter built only from
    the candidate's real resume facts (matched skills + most relevant bullets)."""
    title = job.get("title", "Target Role")
    company = job.get("company", "Target Company")
    name = resume.name or candidate.name or "[Your Name]"
    matched = (", ".join(gaps["matched"][:6]) or ", ".join(resume.skills[:6])
               or candidate.skills or "relevant analytics skills")
    top_bullets = sorted((resume.bullets or []),
                         key=lambda b: -_score_bullet(b, set(gaps["job_skills"]), _jd_terms(job)))[:2]
    years = f"{resume.total_years:.0f}+ years of " if resume.total_years else ""
    opening = (_period(f"I am writing to express my strong interest in the {title} "
                       f"position at {company}")
               + f" As a {resume.inferred_seniority} professional with {years}experience, "
               f"I am confident my background aligns closely with this role.")
    body = f"My most relevant strengths for this position include {matched}. "
    if top_bullets:
        body += "In particular, " + "; ".join(b.rstrip(". ") for b in top_bullets) + "."
    closing = (_period(f"I would welcome the chance to discuss how my experience can "
                       f"contribute to {company}")
               + " Thank you for your time and consideration.")
    lines = [f"# {name}"]
    if resume.email:
        lines.append(resume.email)
    lines += ["", "Dear Hiring Team,", "", opening, "", body, "", closing,
              "", "Sincerely,", name]
    change_log = [
        f"Addressed the letter to {company} for the {title} role.",
        f"Led with the skills you and this job share: {matched}.",
        "Every claim is grounded in your resume — nothing invented.",
    ]
    warnings = []
    if not resume.raw_text.strip():
        warnings.append("Generated from your form fields (no resume uploaded) — fill in "
                        "specifics and replace [Your Name] before sending.")
    return {"tier": "deterministic", "markdown": "\n".join(lines),
            "change_log": change_log, "gaps": gaps, "warnings": warnings, "llm_debug": None}


def cover_letter(resume: ResumeProfile, job: dict, candidate: CandidateProfile,
                 gaps: dict | None = None) -> dict:
    """A tailored cover letter for the selected job. Always uses LLM when
    available — falls back to a deterministic template only if no API key."""
    if gaps is None:
        gaps = gap_analysis(resume.skills or list(candidate.skill_set()), job)
    source = resume.raw_text.strip()
    if not source:
        source = _profile_as_resume(candidate)
    if llm.available():
        data = llm.complete_json(
            _COVER_PROMPT.format(
                title=job.get("title", ""), company=job.get("company", ""),
                description=str(job.get("description", ""))[:1500],
                job_skills=", ".join(gaps["job_skills"]) or "n/a",
                forbidden=", ".join(gaps["missing"]) or "none",
                resume=source[:6000]),
            system=_COVER_SYSTEM, max_tokens=1600)
        if data and data.get("cover_letter_markdown"):
            markdown = str(data["cover_letter_markdown"])
            output_skills = set(extract_skills(markdown))
            original_skills = {s.lower() for s in resume.skills}
            title_skills = set(extract_skills(job.get("title", "")))
            fabricated = [s for s in gaps["missing"]
                          if s in output_skills and s not in original_skills and s not in title_skills]
            warnings = []
            if fabricated:
                warnings.append("Possible fabrication — the letter mentions skills not in your "
                                f"resume: {', '.join(fabricated)}. Verify or remove before sending.")
            cl = data.get("change_log")
            return {"tier": "llm", "markdown": markdown,
                    "change_log": [str(c) for c in cl][:8] if isinstance(cl, list)
                    else ["Cover letter generated via LLM."],
                    "gaps": gaps, "warnings": warnings, "llm_debug": llm.last_call()}
    return _cover_deterministic(resume, job, candidate, gaps)


# ----------------------------------------------------------------- entry point
def tailor_resume(resume: ResumeProfile, job: dict, candidate: CandidateProfile,
                  intensity: str = "full", one_page: bool = False,
                  model: str | None = None, thinking: bool = False) -> dict:
    resume_skills = resume.skills or list(candidate.skill_set())
    gaps = gap_analysis(resume_skills, job)
    if not resume.raw_text.strip():
        return generate_from_profile(candidate, job, gaps)   # no uploaded resume
    if llm.available():
        out = tailor_with_llm(resume, job, gaps, intensity=intensity, one_page=one_page,
                              model=model, thinking=thinking)
        if out:
            return out
    if intensity == "light":
        return tailor_light_deterministic(resume, job, candidate, gaps)
    return tailor_deterministic(resume, job, candidate, gaps)


def generate_resume(candidate: CandidateProfile, job: dict) -> str:
    """Backwards-compatible string API (used by older callers)."""
    resume = ResumeProfile(
        raw_text=candidate.resume_text,
        skills=list(candidate.skill_set()),
        bullets=[l.strip() for l in candidate.resume_text.split("\n") if len(l.strip()) >= 35],
    )
    return tailor_resume(resume, job, candidate)["markdown"]
