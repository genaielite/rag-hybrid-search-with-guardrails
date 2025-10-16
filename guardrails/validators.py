from typing import Dict, Any, Tuple
from guardrails.validators import register_validator, ValidationResult, PassResult, FailResult

@register_validator(name="local/ensure_citations_present")
def ensure_citations_present(o: Dict[str, Any]) -> ValidationResult:
    ans = o.get("answer", "")
    print(f"Validating answer in register_validator: {ans}")
    cites = o.get("citations", [])
    if not cites:
        return FailResult(error_message="No citations produced")
    import re
    if not re.search(r"\[[^\]]+:\S+\]", ans):
        return FailResult(error_message="Missing inline citation tags")
    return PassResult()
