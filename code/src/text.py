import re
from . import config


def normalize_location(value) -> str:
    if isinstance(value, dict):
        value = value.get("name") or value.get("addressCountry") or value.get("country") or ""
    text = str(value or "").strip().lower()
    aliases = {
        "us": "US",
        "usa": "US",
        "united states": "US",
        "u.s.": "US",
        "gb": "UK",
        "uk": "UK",
        "united kingdom": "UK",
        "england": "UK",
    }
    return aliases.get(text, str(value or "").strip())


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-]*", str(text).lower())


def extract_skills(text: str) -> list[str]:
    lowered = str(text or "").lower()
    found = []
    for skill in config.SKILLS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, lowered):
            found.append(skill)
    return found


def split_csv(text: str) -> list[str]:
    return [part.strip() for part in str(text or "").split(",") if part.strip()]


def parse_years(text: str) -> int:
    lowered = str(text or "").lower()
    word_nums = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }
    match = re.search(r"(\d{1,2})\s*\+?\s*(?:to|-|–|—)?\s*\d{0,2}\s*years?", lowered)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:minimum|at least)\s+(?:of\s+)?(\d{1,2})\s+years?", lowered)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:minimum|at least)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\s+years?", lowered)
    if match:
        return word_nums[match.group(1)]
    return 0


def job_document(row: dict) -> str:
    return " ".join([
        str(row.get("title", "")),
        str(row.get("required_skills", "")),
        str(row.get("description", "")),
        str(row.get("seniority", "")),
    ])
