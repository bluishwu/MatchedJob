import numpy as np
from src import config
from src.data import load_jobs
from src.feedback import FeedbackRanker
from src.rank import JobRanker
from server import PRESETS, _profile_from_form


def _build_profile(name):
    form = dict(PRESETS[name])
    form["resume_text"] = ""
    return _profile_from_form(form)


def keyword_baseline(jobs, profile, k=10):
    terms = [term.strip().lower() for term in profile.target_roles.replace(",", " ").split() if len(term) > 2]
    scored = []
    for row in jobs.to_dict("records"):
        text = f"{row['title']} {row['description']}".lower()
        score = sum(text.count(term) for term in terms)
        scored.append((score, row))
    return [row for _, row in sorted(scored, key=lambda item: item[0], reverse=True)[:k]]


def relevant_for_aisha(row):
    title = str(row["title"]).lower()
    ml = any(term in title for term in ["machine learning", "ml", "scientist", "ai engineer", "applied",
                                         "data engineer", "data analyst", "analytics"])
    not_senior = row["seniority"] in {"intern", "junior", "mid"}
    no_defence = "defence" not in str(row["description"]).lower() and "defense" not in str(row["description"]).lower()
    return int(ml and not_senior and int(row["min_years"]) <= 4 and no_defence)


def precision_at_10(rows, relevance_fn):
    return sum(relevance_fn(row) for row in rows[:10]) / max(1, min(10, len(rows)))


def persona_pass(name, rows):
    if len(rows) < 10:
        return False
    if name == "Aisha":
        return all(row["seniority"] not in {"senior", "staff", "principal"} and int(row["min_years"]) <= 4 for row in rows[:10])
    if name == "Marcus":
        return all(int(row["min_years"]) <= 2 and row["contract_type"] not in {"contract", "temporary", "internship"} for row in rows[:10])
    if name == "Priya":
        return all(row["seniority"] != "junior" and int(row["company_size"]) >= 100 for row in rows[:10])
    if name == "Kenji":
        return all(row["contract_type"] == "full-time" and int(row["sponsor_h1b"]) == 1 for row in rows[:10])
    return False


def main():
    jobs = load_jobs()
    ranker = JobRanker(jobs)
    weights = np.array([config.DEFAULT_WEIGHTS[key] for key in config.DEFAULT_WEIGHTS])

    aisha = _build_profile("Aisha")
    ranked = ranker.rank(aisha, weights, k=10)
    keyword = keyword_baseline(jobs, aisha, k=10)
    print("Matching quality: Aisha Precision@10")
    print(f"  Keyword baseline: {precision_at_10(keyword, relevant_for_aisha):.2f}")
    print(f"  Dense ranker     : {precision_at_10(ranked, relevant_for_aisha):.2f}")

    print("\nAdaptive learning: simulated Aisha preference for large companies (>= 5 000 employees)")
    print("  (Aisha has no company-size hard filter; initial results mix large and small)")
    print("  Each round: accept large-company jobs, reject small-company jobs from wider pool.")
    feedback = FeedbackRanker(lr=0.10)
    history = []
    for round_num in range(11):
        rows = ranker.rank(aisha, feedback.weights, k=20, top_n=2000)
        large_share = sum(int(row["company_size"]) >= 5000 for row in rows[:20]) / max(1, len(rows[:20]))
        mean_feat = np.mean([row["features"][5] for row in rows[:20]]) if rows else 0
        history.append((round_num, large_share, mean_feat, feedback.as_dict()))
        wide = ranker.rank(aisha, feedback.weights, k=80, top_n=2500)
        pos = [row["features"] for row in wide if int(row["company_size"]) >= 5000]
        neg = [row["features"] for row in wide if int(row["company_size"]) < 5000]
        feedback.update_pairwise(pos, neg)
    print(f"  {'round':>5}  {'large-co@20':>11}  {'co_feature':>10}  {'company_wt':>10}  {'semantic_wt':>11}  {'skill_wt':>8}")
    for round_num, share, feat, w in history:
        print(f"  {round_num:>5}  {share:>11.0%}  {feat:>10.3f}  {w['company']:>10.2f}  {w['semantic']:>11.2f}  {w['skill']:>8.2f}")
    print(f"  large-co share: {history[0][1]:.0%} → {history[-1][1]:.0%}")
    print(f"  company feature: {history[0][2]:.3f} → {history[-1][2]:.3f}")
    print(f"  company weight: {history[0][3]['company']:.2f} → {history[-1][3]['company']:.2f}")

    print("\nPersona constraint checks")
    for name in PRESETS:
        profile = _build_profile(name)
        rows = ranker.rank(profile, weights, k=10)
        print(f"  {name:<7}: {'PASS' if persona_pass(name, rows) else 'FAIL'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
