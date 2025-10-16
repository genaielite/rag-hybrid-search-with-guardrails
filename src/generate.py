from typing import List, Dict
from openai import OpenAI
from src.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL, MAX_CONTEXT_TOKENS

client_oa = OpenAI(api_key=OPENAI_API_KEY)

SYSTEM_PROMPT = (
    "You are a helpful, precise assistant. Answer the user's question using only the provided context. "
    "If the answer is not fully contained in the context, say you don't have enough information. "
    "Cite sources as [source:section] at the end of relevant sentences."
)


def build_context(snippets: List[Dict], max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    acc, used = [], 0
    for s in snippets:
        text = s["text"].strip().replace("\n", " ")
        tag = f"[{s['source']}:{s['section']}]"
        block = f"{tag} {text}"
        tlen = len(block.split())
        if used + tlen > max_tokens:
            break
        acc.append(block)
        used += tlen
    return "\n\n".join(acc)
