from dataclasses import dataclass, field
from .skills import extract_skills          # rich ~60-skill ontology (was 24-word)
from .text import split_csv


@dataclass
class CandidateProfile:
    name: str = ""                      # known for presets/personas, else blank
    resume_text: str = ""
    resume_was_uploaded: bool = False
    background: str = ""
    target_roles: str = ""
    skills: str = ""
    locations: list[str] = field(default_factory=list)
    min_salary: int = 0
    max_seniority: str = "principal"
    min_seniority: str = "intern"
    min_years: int = 0
    max_years: int = 99
    remote_can_bypass_location: bool = False
    exclude_remote: bool = False
    exclude_contract: bool = False
    require_sponsorship: bool = False
    min_company_size: int = 0
    dealbreaker_keywords: list[str] = field(default_factory=list)

    @classmethod
    def from_form(
        cls,
        resume_text: str,
        resume_was_uploaded: bool,
        background: str,
        target_roles: str,
        skills: str,
        locations_csv: str,
        min_salary: int,
        max_seniority: str,
        min_seniority: str,
        min_years: int,
        max_years: int,
        remote_can_bypass_location: bool,
        exclude_remote: bool,
        exclude_contract: bool,
        require_sponsorship: bool,
        min_company_size: int,
        dealbreakers_csv: str,
    ):
        extracted = extract_skills(resume_text + " " + background)
        merged_skills = ", ".join(dict.fromkeys(split_csv(skills) + extracted))
        return cls(
            resume_text=resume_text,
            resume_was_uploaded=resume_was_uploaded,
            background=background,
            target_roles=target_roles,
            skills=merged_skills,
            locations=split_csv(locations_csv),
            min_salary=min_salary,
            max_seniority=max_seniority,
            min_seniority=min_seniority,
            min_years=min_years,
            max_years=max_years,
            remote_can_bypass_location=remote_can_bypass_location,
            exclude_remote=exclude_remote,
            exclude_contract=exclude_contract,
            require_sponsorship=require_sponsorship,
            min_company_size=min_company_size,
            dealbreaker_keywords=split_csv(dealbreakers_csv),
        )

    def skill_set(self) -> set[str]:
        explicit = {skill.lower() for skill in split_csv(self.skills)}
        extracted = set(extract_skills(self.skills))
        return explicit | extracted

    def query(self) -> str:
        return ". ".join(
            part for part in [
                self.target_roles,
                f"Skills: {self.skills}",
                f"Background: {self.background}",
                self.resume_text[:1200],
            ]
            if part.strip()
        )
