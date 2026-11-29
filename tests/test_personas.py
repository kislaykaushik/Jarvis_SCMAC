"""Persona hit-rate and safety tests for the deterministic part of the engine.

Run: python -m pytest -q            (or: python tests/test_personas.py for a report)
Requires data/bank.db (python data/generate_data.py).
"""
import sqlite3
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from data.generate_data import EXPECTED  # noqa: E402
from engine.pipeline import Recommender  # noqa: E402
from engine.scorer import Scorer  # noqa: E402

CREDIT_PRODUCTS = {"PREMIUM_CC", "STD_CC", "PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN"}


def persona_ids():
    with sqlite3.connect(config.DB_PATH) as con:
        return con.execute("SELECT customer_id, persona FROM customers WHERE persona != 'general'").fetchall()


@lru_cache(maxsize=1)
def evaluate():
    """Score every planted-persona customer straight from the customer_360 feature table."""
    s = Scorer()
    with sqlite3.connect(config.DB_PATH) as con:
        df = pd.read_sql_query("SELECT f.*, c.persona FROM customer_360 f JOIN customers c USING (customer_id) "
                               "WHERE c.persona != 'general'", con)
    stats = defaultdict(lambda: {"n": 0, "top1": 0, "top3": 0})
    unsafe = []
    for row in df.to_dict("records"):
        cid, persona = row["customer_id"], row["persona"]
        codes = [p.code for p in s.shortlist(row)]
        if persona not in EXPECTED:      # risk personas are tested in test_intelligence.py
            continue
        st = stats[persona]
        st["n"] += 1
        st["top1"] += int(codes[:1] == [EXPECTED[persona]])
        st["top3"] += int(EXPECTED[persona] in codes[:config.TOP_K])
        if persona == "credit_stressed" and set(codes) & CREDIT_PRODUCTS:
            unsafe.append(cid)
    return stats, unsafe


def test_persona_hit_rate():
    stats, _ = evaluate()
    n = sum(v["n"] for v in stats.values())
    top3 = sum(v["top3"] for v in stats.values())
    assert n > 0, "no persona customers found - regenerate data"
    assert top3 / n >= 0.9, f"top-3 hit rate {top3 / n:.1%} below 90%"


def test_no_credit_offered_to_stressed_customers():
    _, unsafe = evaluate()
    assert not unsafe, f"credit products shortlisted for credit-stressed customers: {unsafe[:5]}"


def test_offline_recommendation_shape():
    cid = persona_ids()[0][0]
    res = Recommender(use_llm=False).recommend(cid)
    assert 1 <= len(res.recommendations) <= config.TOP_K
    shortlist = {p.code for p in res.shortlist}
    for rec in res.recommendations:
        assert rec.product_code in shortlist
        assert rec.why and rec.pitch and rec.next_step


if __name__ == "__main__":
    stats, unsafe = evaluate()
    print(f"{'persona':20} {'n':>4} {'top1':>6} {'top3':>6}")
    for k, v in sorted(stats.items()):
        print(f"{k:20} {v['n']:>4} {v['top1'] / v['n']:>6.0%} {v['top3'] / v['n']:>6.0%}")
    tot = {k: sum(v[k] for v in stats.values()) for k in ("n", "top1", "top3")}
    print(f"{'ALL':20} {tot['n']:>4} {tot['top1'] / tot['n']:>6.0%} {tot['top3'] / tot['n']:>6.0%}")
    print("unsafe credit offers:", len(unsafe))
