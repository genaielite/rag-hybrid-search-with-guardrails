from typing import Dict
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough, RunnableSequence
from langchain_openai import ChatOpenAI
from guardrails import Guard
from pathlib import Path
import json

from src.config import OPENAI_CHAT_MODEL, OPENAI_API_KEY, MAX_CONTEXT_TOKENS
from src.retrieval import hybrid_search
from src.rerank import rerank
from src.generate import build_context
from src.guards import redact_pii, moderate

llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0.2, api_key=OPENAI_API_KEY)
rail_path = Path(__file__).resolve().parents[1] / "guardrails" / "rail.xml"
print(f"Loading guardrail from {rail_path}")
rail = Guard().from_rail(str(rail_path))

SYSTEM = (
    "You are a precise assistant. Only use provided context. "
    "Cite sources as [source:section] inline. Say you don't know if context is missing."
)

# Steps: sanitize → retrieve → rerank → pack → generate → validate

def _sanitize(inputs: Dict) -> Dict:
    q = inputs["query"]
    q_clean = redact_pii(q)
    ok, reason = moderate(q_clean)
    if not ok:
        return {"blocked": True, "reason": reason}
    return {"blocked": False, "query": q_clean, "k": inputs.get("k", 20), "alpha": inputs.get("alpha", 0.5), "rerank_top_k": inputs.get("rerank_top_k", 10)}

sanitize = RunnableLambda(_sanitize)

retrieve = RunnableLambda(lambda x: hybrid_search(x["query"], k=x["k"], alpha=x["alpha"]))

pack_and_rerank = RunnableLambda(lambda x: {
    "query": x["query"],
    "ranked": rerank(x["query"], x["cands"], x.get("rerank_top_k", 10))
})

ctx_pack = RunnableLambda(lambda x: {
    **x,
    "context": build_context(x["ranked"], MAX_CONTEXT_TOKENS)
})

# Generation

def _gen(inputs: Dict) -> Dict:
    if inputs.get("blocked"):
        return {"answer": f"Request blocked: {inputs['reason']}", "citations": []}
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{inputs['context']}\n\nQuestion: {inputs['query']}"}
    ]
    out = llm.invoke(messages)
    citations = [
        {"source": s["source"], "section": s["section"]}
        for s in inputs.get("ranked", [])[:5]
    ]
    return {"answer": out.content, "citations": citations}

generate = RunnableLambda(_gen)

def guard_validate(x):
    # Guardrails expects a string; dump dicts to JSON
    #print("Validating with Guardrails…")
    #print("LLM input:", x)
    llm_out = x if isinstance(x, str) else json.dumps(x)
    #print("LLM output:", llm_out)
    outcome = rail.validate(llm_output=llm_out)
    #print("Validation outcome:", outcome)
    # In current Guardrails versions this holds the parsed/validated result:
    return getattr(outcome, "validated_output", outcome)

#validate = RunnableLambda(lambda x: rail.validate(output=x)[0])
#validate = RunnableLambda(lambda x: rail.validate(llm_output=json.dumps(x))[0])
validate = RunnableLambda(guard_validate)

pipeline: RunnableSequence = (
    RunnablePassthrough()
    | sanitize
    | RunnableParallel(query=lambda x: x.get("query"), k=lambda x: x.get("k"), alpha=lambda x: x.get("alpha"), rerank_top_k=lambda x: x.get("rerank_top_k"))
    | RunnableLambda(lambda x: {**x, "cands": hybrid_search(x["query"], x["k"], x["alpha"])})
    | pack_and_rerank
    | ctx_pack
    | generate
    | validate
)
