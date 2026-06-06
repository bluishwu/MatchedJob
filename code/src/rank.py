from __future__ import annotations

from datetime import datetime
import re
import numpy as np
import pandas as pd
from . import config
from .embed import load_encoder
from .profile import CandidateProfile
from .text import normalize_location, tokenize


class JobRanker:
    def __init__(self, jobs: pd.DataFrame):
        self.jobs = jobs.reset_index(drop=True)
        self.embeddings = np.load(config.EMBEDDINGS_NPY)
        self.job_ids = np.load(config.JOB_IDS_NPY, allow_pickle=True)
        self.encoder = load_encoder()
        self.id_to_row = {job_id: idx for idx, job_id in enumerate(self.jobs["job_id"])}
        self.index = None
        try:
            import faiss

            self.index = faiss.read_index(str(config.FAISS_INDEX))
            if hasattr(self.index, "hnsw"):
                self.index.hnsw.efSearch = 96
        except Exception:
            self.index = None

    def candidates(self, profile: CandidateProfile, top_n: int = 1200) -> list[tuple[pd.Series, float]]:
        query = self.encoder.encode(profile.query())
        if self.index is not None:
            scores, indices = self.index.search(query.astype("float32"), min(top_n, len(self.jobs)))
            sims = scores[0]
            candidate_indices = indices[0]
        else:
            sims_all = self.embeddings @ query[0]
            candidate_indices = np.argsort(-sims_all)[:top_n]
            sims = sims_all[candidate_indices]
        output = []
        for score, emb_index in zip(sims, candidate_indices):
            if emb_index < 0:
                continue
            job_id = self.job_ids[emb_index]
            row = self.jobs.iloc[self.id_to_row[job_id]]
            output.append((row, float(score)))
        return output

    @staticmethod
    def passes(row: pd.Series, profile: CandidateProfile) -> tuple[bool, str]:
        seniority = str(row.get("seniority", "mid")).lower()
        order = config.SENIORITY_ORDER
        if order.get(seniority, 2) > order.get(profile.max_seniority, 5):
            return False, f"seniority {seniority} exceeds {profile.max_seniority}"
        if order.get(seniority, 2) < order.get(profile.min_seniority, 0):
            return False, f"seniority {seniority} below {profile.min_seniority}"
        required_years = int(row.get("min_years", 0))
        if required_years < profile.min_years:
            return False, f"requires only {required_years} years"
        if required_years > profile.max_years:
            return False, f"requires {row.get('min_years')} years"
        if profile.exclude_remote and int(row.get("remote", 0)) == 1:
            return False, "remote excluded"
        if profile.exclude_contract and str(row.get("contract_type", "")).lower() in {"contract", "temporary", "internship"}:
            return False, f"contract type {row.get('contract_type')} excluded"
        if profile.min_salary and pd.notna(row.get("salary_max")) and float(row.get("salary_max")) < profile.min_salary:
            return False, f"salary below {profile.min_salary}"
        if profile.min_company_size and int(row.get("company_size", 0)) < profile.min_company_size:
            return False, f"company size below {profile.min_company_size}"
        if profile.require_sponsorship and int(row.get("sponsor_h1b", 0)) != 1:
            return False, "H-1B sponsorship not available"
        if profile.locations:
            wanted = {normalize_location(loc) for loc in profile.locations}
            country = normalize_location(row.get("country", ""))
            city = str(row.get("city", ""))
            remote_bypass = profile.remote_can_bypass_location and int(row.get("remote", 0)) == 1
            if country not in wanted and city not in wanted and not remote_bypass:
                return False, "location does not match"
        blob = f"{row.get('title', '')} {row.get('company', '')} {row.get('description', '')}".lower()
        for keyword in profile.dealbreaker_keywords:
            if keyword.lower() and keyword.lower() in blob:
                return False, f"contains dealbreaker keyword {keyword}"
        return True, ""

    @staticmethod
    def features(row: pd.Series, profile: CandidateProfile, semantic: float) -> np.ndarray:
        job_skills = {part.strip().lower() for part in str(row.get("required_skills", "")).split(",") if part.strip()}
        profile_skills = profile.skill_set()
        skill = len(job_skills & profile_skills) / max(1, len(job_skills | profile_skills))
        role_terms = [term for term in tokenize(profile.target_roles) if len(term) > 2]
        title = str(row.get("title", "")).lower()
        role = sum(1 for term in role_terms if term in title) / max(1, len(role_terms))
        salary_value = pd.to_numeric(row.get("salary_max"), errors="coerce")
        salary = min(1.0, float(salary_value) / 275000.0) if pd.notna(salary_value) else 0.35
        try:
            posted = datetime.fromisoformat(str(row.get("posted_date")))
            recency = max(0.0, 1.0 - (datetime(2026, 6, 4) - posted).days / 120.0)
        except ValueError:
            recency = 0.5
        company = min(1.0, np.log1p(int(row.get("company_size", 0))) / np.log1p(200000))
        sponsorship = float(int(row.get("sponsor_h1b", 0)))
        values = {
            "semantic": max(0.0, min(1.0, semantic)),
            "skill": skill,
            "role": role,
            "salary": salary,
            "recency": recency,
            "company": company,
            "sponsorship": sponsorship,
        }
        return np.array([values[name] for name in config.DEFAULT_WEIGHTS], dtype="float64")

    @staticmethod
    def filter_trace(row: pd.Series, profile: CandidateProfile) -> list[dict]:
        """The hard-filter checks that were active, with pass/fail — for the UI trace."""
        order = config.SENIORITY_ORDER
        sen = str(row.get("seniority", "mid")).lower()
        ry = int(row.get("min_years", 0))
        checks = [
            (f"seniority '{sen}' within [{profile.min_seniority}…{profile.max_seniority}]",
             order.get(profile.min_seniority, 0) <= order.get(sen, 2) <= order.get(profile.max_seniority, 5)),
            (f"required years {ry} within [{profile.min_years}…{profile.max_years}]",
             profile.min_years <= ry <= profile.max_years),
        ]
        if profile.exclude_remote:
            checks.append(("not remote-only", int(row.get("remote", 0)) == 0))
        if profile.exclude_contract:
            checks.append((f"contract '{row.get('contract_type')}' allowed",
                           str(row.get("contract_type", "")).lower() not in {"contract", "temporary", "internship"}))
        if profile.min_salary:
            sal = row.get("salary_max")
            checks.append((f"salary ≥ {profile.min_salary:,}",
                           not pd.notna(sal) or float(sal) >= profile.min_salary))
        if profile.min_company_size:
            checks.append((f"company size ≥ {profile.min_company_size:,}",
                           int(row.get("company_size", 0)) >= profile.min_company_size))
        if profile.require_sponsorship:
            checks.append(("sponsors H-1B", int(row.get("sponsor_h1b", 0)) == 1))
        if profile.locations:
            checks.append((f"location in {profile.locations} (or remote)", True))
        if profile.dealbreaker_keywords:
            checks.append((f"no dealbreaker keywords {profile.dealbreaker_keywords}", True))
        return [{"check": c, "ok": bool(ok)} for c, ok in checks]

    @staticmethod
    def explanation(feature_vector: np.ndarray, weights: np.ndarray) -> list[str]:
        labels = {
            "semantic": "semantic fit to profile/resume",
            "skill": "overlap with required skills",
            "role": "title matches target roles",
            "salary": "compensation level",
            "recency": "recent posting",
            "company": "larger/stable employer",
            "sponsorship": "visa sponsorship signal",
        }
        contributions = feature_vector * weights
        ranked = sorted(zip(config.DEFAULT_WEIGHTS, contributions), key=lambda item: -item[1])
        return [f"{labels[name]} (+{score:.2f})" for name, score in ranked[:4] if score > 0]

    def rank(self, profile: CandidateProfile, weights: np.ndarray, k: int = 10, top_n: int = 1200) -> list[dict]:
        names = list(config.DEFAULT_WEIGHTS)
        candidates = self.candidates(profile, top_n=top_n)
        results, rejected = [], 0
        for retrieval_rank, (row, semantic) in enumerate(candidates, 1):
            ok, reason = self.passes(row, profile)
            if not ok:
                rejected += 1
                continue
            feature_vector = self.features(row, profile, semantic)
            score = float(np.dot(weights, feature_vector))
            feature_detail = [
                {"feature": n, "value": round(float(feature_vector[idx]), 3),
                 "weight": round(float(weights[idx]), 3),
                 "contribution": round(float(feature_vector[idx] * weights[idx]), 4)}
                for idx, n in enumerate(names)]
            result = row.to_dict()
            result.update({
                "score": round(score, 4),
                "features": feature_vector.tolist(),
                "why": self.explanation(feature_vector, weights),
                "semantic": round(float(semantic), 4),
                "retrieval_rank": retrieval_rank,
                "feature_detail": feature_detail,
                "filter_trace": self.filter_trace(row, profile),
            })
            results.append(result)
        results.sort(key=lambda item: item["score"], reverse=True)
        self.last_stats = {
            "total_jobs": len(self.jobs), "retrieved": len(candidates),
            "rejected": rejected, "passed": len(results), "top_n": top_n,
            "query": profile.query()[:300],
            "encoder": self.encoder.describe(),
            "index": "FAISS HNSW (ANN)" if self.index is not None else "NumPy brute-force cosine",
        }
        return results[:k]
