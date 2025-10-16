import re
from typing import Tuple
from openai import OpenAI
from src.config import OPENAI_API_KEY

client_oa = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b\+?\d[\d\s\-]{8,}\b")
KEY_RE = re.compile(r"(sk-[A-Za-z0-9]{20,})|(AKIA[0-9A-Z]{16})|(ghp_[A-Za-z0-9]{36})")
REDACT_TOKEN = "<redacted>"

def redact_pii(text: str) -> str:
    text = EMAIL_RE.sub(REDACT_TOKEN, text)
    text = PHONE_RE.sub(REDACT_TOKEN, text)
    text = KEY_RE.sub(REDACT_TOKEN, text)
    return text

# Optional OpenAI moderation

def moderate(text: str) -> Tuple[bool, str]:
    if not client_oa:
        return True, "moderation disabled"
    try:
        resp = client_oa.moderations.create(model="omni-moderation-latest", input=text)
        flagged = resp.results[0].flagged
        return (not flagged, "flagged" if flagged else "ok")
    except Exception as e:
        return True, f"moderation_error:{e}"
