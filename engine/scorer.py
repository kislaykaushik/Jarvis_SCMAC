"""Eligibility filter + rule-based propensity scorer driven by data/products.json."""
import json
import operator
from dataclasses import dataclass, field
from typing import Dict, List

import config
from engine.formatting import fmt_value, render

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt,
       "==": operator.eq, "!=": operator.ne,
       "in": lambda a, b: a in b, "not_in": lambda a, b: a not in b}


def load_catalogue(path=config.PRODUCTS_PATH) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["products"]


def check(rule: Dict, features: Dict) -> bool:
    value = features.get(rule["f"])
    if value is None:
        return False
    try:
        return bool(OPS[rule["op"]](value, rule["v"]))
    except TypeError:
        return False


def describe_rule(rule: Dict, features: Dict) -> str:
    """Human-readable failed rule, e.g. 'cibil_score is 640, needs >= 700'."""
    actual = features.get(rule["f"])
    kind = "inr" if any(k in rule["f"] for k in ("income", "spend", "balance", "amb", "td_total", "relationship")) \
        and not rule["f"].endswith("_pct") else "text"
    shown = fmt_value(rule["f"], actual, kind) if actual is not None else "missing"
    target = fmt_value(rule["f"], rule["v"], kind) if not isinstance(rule["v"], list) else ", ".join(rule["v"])
    return f"{rule['f']} is {shown}, needs {rule['op']} {target}"


@dataclass
class ScoredProduct:
    code: str
    name: str
    eligible: bool
    score: int = 0
    reasons: List[str] = field(default_factory=list)          # matched signals, rendered with customer values
    failed_rules: List[str] = field(default_factory=list)     # why ineligible
    product: Dict = field(default_factory=dict, repr=False)


class Scorer:
    def __init__(self, catalogue: List[Dict] = None):
        self.catalogue = catalogue or load_catalogue()
        self.by_code = {p["code"]: p for p in self.catalogue}

    def score_product(self, product: Dict, features: Dict) -> ScoredProduct:
        elig = product.get("eligibility", {})
        failed = [describe_rule(r, features) for r in elig.get("all", []) if not check(r, features)]
        any_rules = elig.get("any", [])
        if any_rules and not any(check(r, features) for r in any_rules):
            failed.append("none of: " + "; ".join(describe_rule(r, features) for r in any_rules))
        sp = ScoredProduct(product["code"], product["name"], eligible=not failed, failed_rules=failed, product=product)
        if sp.eligible:
            matched = [s for s in product.get("signals", []) if check(s, features)]
            matched.sort(key=lambda s: -s["w"])
            sp.score = int(min(100, product.get("base", 0) + sum(s["w"] for s in matched)))
            sp.reasons = [render(s["reason"], features) for s in matched]
        return sp

    def score_all(self, features: Dict) -> List[ScoredProduct]:
        scored = [self.score_product(p, features) for p in self.catalogue]
        return sorted(scored, key=lambda s: (s.eligible, s.score), reverse=True)

    def shortlist(self, features: Dict, k: int = config.SHORTLIST_SIZE) -> List[ScoredProduct]:
        return [s for s in self.score_all(features) if s.eligible and s.reasons][:k]
