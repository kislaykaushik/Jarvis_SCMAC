"""Generate the synthetic banking knowledge base -> data/bank.db (SQLite).

Tables: customers, casa_accounts, balance_history, term_deposits, transactions, products_held,
external_features, investments (AUM history), monthly_flows, macro_indicators, outcomes (historical
churn labels used to train the attrition model), customer_360 (materialised feature view / digital twin state).

Run:  python data/generate_data.py            (uses config.N_CUSTOMERS)
      python data/generate_data.py --n 1000
"""
import argparse
import sqlite3
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

CATS = ["travel", "dining", "shopping", "grocery", "fuel", "rent", "emi",
        "insurance", "investment", "utilities", "cash", "transfer"]
CI = {c: i for i, c in enumerate(CATS)}
FIXED_CATS = {"rent", "emi", "insurance", "investment"}  # one debit per month
FREQ = {"travel": 2, "dining": 6, "shopping": 4, "grocery": 6, "fuel": 4, "utilities": 3,
        "cash": 2, "transfer": 2}
CHANNELS = {
    "travel": (["card", "UPI", "NEFT"], [0.55, 0.35, 0.10]),
    "dining": (["UPI", "card", "POS"], [0.6, 0.25, 0.15]),
    "shopping": (["card", "UPI", "POS"], [0.45, 0.4, 0.15]),
    "grocery": (["UPI", "POS", "card"], [0.6, 0.3, 0.1]),
    "fuel": (["UPI", "POS", "card"], [0.5, 0.35, 0.15]),
    "rent": (["NEFT", "UPI"], [0.6, 0.4]),
    "emi": (["NACH"], [1.0]),
    "insurance": (["NACH", "NEFT"], [0.7, 0.3]),
    "investment": (["NACH"], [1.0]),
    "utilities": (["UPI", "NEFT"], [0.8, 0.2]),
    "cash": (["ATM"], [1.0]),
    "transfer": (["UPI", "NEFT", "IMPS"], [0.5, 0.3, 0.2]),
}
MERCHANTS = {
    "travel": ["MakeMyTrip", "IndiGo", "Air India", "Booking.com", "IRCTC", "Taj Hotels", "Uber", "Vistara Holidays"],
    "dining": ["Swiggy", "Zomato", "Starbucks", "Barbeque Nation", "Haldiram's", "Social"],
    "shopping": ["Amazon", "Flipkart", "Myntra", "Croma", "Reliance Trends", "Nykaa"],
    "grocery": ["BigBasket", "DMart", "Blinkit", "Zepto", "Reliance Fresh"],
    "fuel": ["Indian Oil", "HP Petrol", "Bharat Petroleum", "Shell"],
    "rent": ["Rent - Landlord", "NoBroker Rent"],
    "emi": ["Loan EMI - Other Bank", "Bajaj Finserv EMI", "Consumer Durable EMI"],
    "insurance": ["LIC Premium", "HDFC Ergo", "Star Health", "ICICI Pru Life"],
    "investment": ["Zerodha", "Groww SIP", "PPF Deposit", "NPS Contribution"],
    "utilities": ["BESCOM", "Airtel", "Jio", "Tata Power", "Mahanagar Gas"],
    "cash": ["ATM Withdrawal"],
    "transfer": ["UPI Transfer", "IMPS Transfer", "Family Transfer"],
}
CITIES = {1: ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Kolkata"],
          2: ["Jaipur", "Lucknow", "Indore", "Bhubaneswar", "Kochi", "Nagpur", "Chandigarh"],
          3: ["Cuttack", "Mysuru", "Nashik", "Guntur", "Ranchi", "Dehradun"]}
PERSONA_MIX = {"general": 0.47, "churn_risk": 0.05, "wealth_drain": 0.03, "affluent_traveller": 0.05, "young_salaried": 0.06,
               "td_retiree": 0.05, "new_parent": 0.05, "home_seeker": 0.05,
               "idle_saver": 0.05, "credit_stressed": 0.05, "car_intender": 0.05, "hni": 0.04}
# Product each planted persona should get (used by tests/test_personas.py)
EXPECTED = {"affluent_traveller": "PREMIUM_CC", "young_salaried": "STD_CC", "td_retiree": "TD_RENEW",
            "new_parent": "HEALTH_INS", "home_seeker": "HOME_LOAN", "idle_saver": "MF_SIP",
            "credit_stressed": "RD", "car_intender": "CAR_LOAN", "hni": "WEALTH_UPGRADE"}
# Behaviour each risk persona should show (used by tests/test_intelligence.py)
EXPECTED_SIGNAL = {"churn_risk": "high_attrition", "wealth_drain": "aum_decline"}


class Gen:
    """Builds one customer profile (latent parameters) per call."""

    def __init__(self, rng):
        self.r = rng

    def u(self, a, b):
        return float(self.r.uniform(a, b))

    def ri(self, a, b):
        return int(self.r.integers(a, b + 1))

    def pick(self, items, p=None):
        return items[self.r.choice(len(items), p=p)]

    def chance(self, p):
        return bool(self.r.random() < p)

    # ---- base (general population) -------------------------------------
    def base(self):
        age = self.ri(21, 72)
        if age >= 60:
            emp = self.pick(["retired", "self_employed"], [0.8, 0.2])
        elif age <= 23:
            emp = self.pick(["salaried", "student"], [0.6, 0.4])
        else:
            emp = self.pick(["salaried", "self_employed"], [0.75, 0.25])
        inc = float(np.clip(self.r.lognormal(np.log(55000), 0.6), 15000, 600000))
        if emp == "student":
            inc = self.u(8000, 20000)
        renter = self.chance(0.4) and age < 60
        married = age > 26 and self.chance(0.65)
        p = {
            "persona": "general", "age": age, "employer_type": emp, "monthly_income": inc,
            "marital_status": "married" if married else self.pick(["single", "divorced", "widowed"], [0.85, 0.08, 0.07]),
            "dependants": self.ri(0, 3) if married else 0,
            "balance": inc * self.u(0.8, 6), "bal_trend": self.u(-0.15, 0.15),
            "spend": {
                "grocery": inc * self.u(0.06, 0.14), "utilities": inc * self.u(0.03, 0.06),
                "dining": inc * self.u(0.02, 0.07), "shopping": inc * self.u(0.03, 0.09),
                "travel": inc * self.u(0.0, 0.05) if self.chance(0.6) else 0.0,
                "fuel": inc * self.u(0.02, 0.05) if self.chance(0.5) else 0.0,
                "rent": inc * self.u(0.15, 0.25) if renter else 0.0,
                "emi": inc * self.u(0.10, 0.25) if self.chance(0.3) else 0.0,
                "insurance": inc * self.u(0.02, 0.05) if self.chance(0.5) else 0.0,
                "investment": inc * self.u(0.05, 0.12) if self.chance(0.3) else 0.0,
                "cash": inc * self.u(0.02, 0.07), "transfer": inc * self.u(0.03, 0.12),
            },
            "trend": {c: self.u(-0.15, 0.2) for c in CATS},
            "salary_growth": 0.0, "large_debit": self.chance(0.05),
            "tds": [], "held": set(),
            "cibil": int(np.clip(self.r.normal(735, 55), 300, 900)),
            "outside_loans": self.ri(0, 2), "digital": self.ri(15, 95),
            "life_event": self.pick(["none", "marriage", "child", "new_job", "relocation"], [0.86, 0.03, 0.04, 0.04, 0.03]),
            "property_owner": int(not renter and self.chance(0.7)),
            "risk": self.pick(["conservative", "moderate", "aggressive"], [0.4, 0.4, 0.2]),
            "auto_intent": int(self.chance(0.04)), "kyc": "complete" if self.chance(0.95) else "pending",
        }
        if p["spend"]["insurance"] > 0:
            p["held"].add("HEALTH_INS")
        if p["spend"]["investment"] > 0 and self.chance(0.6):
            p["held"].add("MF_SIP")
        if self.chance(0.35) and p["cibil"] >= 700:
            p["held"].add("PREMIUM_CC" if inc >= 150000 and self.chance(0.4) else "CC")
        if p["spend"]["emi"] > 0:
            p["held"].add(self.pick(["PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN"]))
        if self.chance(0.1):
            p["held"].add("RD")
        if self.chance(0.4):
            for _ in range(self.ri(1, 2)):
                p["tds"].append(self._td(inc * self.u(2, 12), self.ri(5, 700)))
        # wealth & behaviour latent parameters (digital twin)
        p.update(aum=inc * self.u(2, 18), aum_redeem=0.0, salary_stop=False,
                 complaints=int(self.r.poisson(0.15)), login_drop=self.u(-0.15, 0.15),
                 churn_bias=float(self.r.normal(0, 0.6)), competitor_offer=int(self.chance(0.08)))
        return p

    def finalize(self, p):
        """Settle derived latent parameters once the persona has overridden the base profile."""
        invests = "MF_SIP" in p["held"] or p["spend"]["investment"] > 0 or p["persona"] in ("hni", "wealth_drain")
        if not invests and not self.chance(0.06):
            p["aum"] = 0.0
        if p["persona"] == "hni":
            p["aum"] = p["monthly_income"] * self.u(20, 50)
        if p["persona"] == "idle_saver":
            p["aum"] = 0.0
        lo, hi = {"conservative": (0.1, 0.3), "moderate": (0.4, 0.6), "aggressive": (0.65, 0.85)}[p["risk"]]
        p["eq_share"] = self.u(lo, hi)
        return p

    def _td(self, principal, days_to_maturity, tenure=None):
        tenure = tenure or self.pick([12, 24, 36, 60])
        return {"principal": round(principal, -3), "days": days_to_maturity, "tenure": tenure,
                "rate": round(self.u(6.5, 7.6), 2)}

    def _no_credit_card(self, p):
        p["held"] -= {"CC", "PREMIUM_CC"}

    # ---- planted personas ------------------------------------------------
    def affluent_traveller(self):
        p = self.base()
        inc = self.u(180000, 400000)
        p.update(persona="affluent_traveller", age=self.ri(28, 50), employer_type="salaried", monthly_income=inc,
                 balance=inc * self.u(1.5, 2.5), cibil=self.ri(770, 850), digital=self.ri(70, 95),
                 risk=self.pick(["moderate", "aggressive"]), large_debit=False)
        p["spend"].update(travel=inc * self.u(0.10, 0.18), dining=inc * self.u(0.05, 0.08),
                          shopping=inc * self.u(0.08, 0.12), emi=0.0)
        p["trend"]["travel"] = self.u(0.3, 0.6)
        self._no_credit_card(p)
        p["held"] -= {"PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN"}
        return p

    def young_salaried(self):
        p = self.base()
        inc = self.u(30000, 60000)
        p.update(persona="young_salaried", age=self.ri(22, 28), employer_type="salaried", monthly_income=inc,
                 marital_status="single", dependants=0, cibil=self.ri(715, 790), digital=self.ri(60, 95),
                 balance=inc * self.u(0.8, 2), life_event="none", outside_loans=0)
        p["spend"].update(shopping=inc * self.u(0.08, 0.12), emi=0.0, insurance=0.0, investment=0.0)
        p["held"] = set()
        p["tds"] = []
        return p

    def td_retiree(self):
        p = self.base()
        inc = self.u(30000, 80000)
        p.update(persona="td_retiree", age=self.ri(61, 75), employer_type="retired", monthly_income=inc,
                 marital_status="married", dependants=0, balance=inc * self.u(2, 5), risk="conservative",
                 digital=self.ri(10, 40), life_event="none", auto_intent=0)
        p["spend"].update(rent=0.0, emi=0.0, travel=inc * self.u(0, 0.03))
        p["held"] -= {"PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN", "MF_SIP"}
        p["tds"] = [self._td(self.u(500000, 2000000), self.ri(5, 28))]
        for _ in range(self.ri(1, 3)):
            p["tds"].append(self._td(self.u(200000, 1000000), self.ri(120, 900)))
        return p

    def new_parent(self):
        p = self.base()
        inc = self.u(50000, 140000)
        p.update(persona="new_parent", age=self.ri(27, 38), employer_type="salaried", monthly_income=inc,
                 marital_status="married", dependants=self.ri(1, 2), life_event="child", property_owner=1,
                 cibil=self.ri(720, 820))
        p["spend"].update(insurance=0.0, rent=0.0, shopping=inc * self.u(0.06, 0.1))
        p["held"].discard("HEALTH_INS")
        p["held"].add("CC")
        return p

    def home_seeker(self):
        p = self.base()
        inc = self.u(80000, 250000)
        p.update(persona="home_seeker", age=self.ri(28, 45), employer_type="salaried", monthly_income=inc,
                 marital_status="married", dependants=self.ri(0, 2), property_owner=0,
                 cibil=self.ri(755, 840), outside_loans=0, life_event="none")
        p["spend"].update(rent=max(18000.0, inc * self.u(0.2, 0.28)), emi=0.0, travel=inc * self.u(0, 0.04))
        p["held"] -= {"HOME_LOAN", "PERSONAL_LOAN", "CAR_LOAN"}
        p["held"].add("CC")
        p["tds"] = [self._td(self.u(300000, 1000000), self.ri(35, 85))]
        return p

    def idle_saver(self):
        p = self.base()
        inc = self.u(60000, 200000)
        p.update(persona="idle_saver", age=self.ri(30, 55), employer_type="salaried", monthly_income=inc,
                 balance=self.u(500000, 900000), bal_trend=self.u(0.0, 0.08),
                 risk=self.pick(["moderate", "aggressive"]), kyc="complete", digital=self.ri(55, 90))
        for c in ("travel", "dining", "shopping", "transfer"):
            p["spend"][c] *= 0.5
        p["spend"].update(investment=0.0, emi=0.0)
        p["held"] -= {"MF_SIP", "PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN"}
        p["tds"] = [self._td(self.u(600000, 1200000), self.ri(200, 700))]
        return p

    def credit_stressed(self):
        p = self.base()
        inc = self.u(25000, 60000)
        p.update(persona="credit_stressed", age=self.ri(25, 45), employer_type="salaried", monthly_income=inc,
                 cibil=self.ri(560, 660), outside_loans=self.ri(2, 4), balance=inc * self.u(0.2, 0.6),
                 bal_trend=self.u(-0.3, -0.1), risk="conservative", life_event="none")
        p["spend"].update(emi=inc * self.u(0.35, 0.5), investment=0.0, travel=0.0)
        p["held"] = {"CC"} if self.chance(0.3) else set()
        p["tds"] = []
        return p

    def car_intender(self):
        p = self.base()
        inc = self.u(50000, 140000)
        p.update(persona="car_intender", age=self.ri(25, 40), employer_type="salaried", monthly_income=inc,
                 salary_growth=self.u(0.2, 0.4), life_event="new_job", auto_intent=1,
                 cibil=self.ri(725, 820), outside_loans=0)
        p["spend"].update(fuel=self.u(4500, 8000), emi=0.0)
        p["held"] -= {"CAR_LOAN", "PERSONAL_LOAN", "HOME_LOAN"}
        p["held"].add("CC")
        return p

    def churn_risk(self):
        """Salary moved to another bank, balances draining, complaints, app usage collapsing."""
        p = self.base()
        inc = self.u(45000, 200000)
        p.update(persona="churn_risk", age=self.ri(26, 50), employer_type="salaried", monthly_income=inc,
                 balance=inc * self.u(1.5, 4), bal_trend=self.u(-0.65, -0.4), salary_stop=True,
                 complaints=self.ri(2, 4), login_drop=self.u(-0.8, -0.5), churn_bias=self.u(1.0, 2.0),
                 competitor_offer=1, cibil=self.ri(700, 820), large_debit=False)
        p["trend"]["transfer"] = self.u(0.8, 1.5)
        return p

    def wealth_drain(self):
        """Affluent investor steadily redeeming funds (moving AUM to a competitor platform)."""
        p = self.base()
        inc = self.u(150000, 450000)
        p.update(persona="wealth_drain", age=self.ri(35, 62), employer_type=self.pick(["salaried", "self_employed"]),
                 monthly_income=inc, balance=inc * self.u(2, 4), aum=inc * self.u(15, 40),
                 aum_redeem=self.u(0.07, 0.12), risk=self.pick(["moderate", "aggressive"]), cibil=self.ri(740, 840),
                 churn_bias=self.u(0.3, 1.0), competitor_offer=int(self.chance(0.6)), login_drop=self.u(-0.5, -0.2))
        p["held"].add("MF_SIP")
        return p

    def hni(self):
        p = self.base()
        inc = self.u(300000, 800000)
        p.update(persona="hni", age=self.ri(40, 65), employer_type=self.pick(["salaried", "self_employed"]),
                 monthly_income=inc, balance=self.u(1200000, 4000000), bal_trend=self.u(0.05, 0.25),
                 cibil=self.ri(760, 860), risk=self.pick(["moderate", "aggressive"]), kyc="complete")
        p["held"] = {"PREMIUM_CC", "MF_SIP", "HEALTH_INS"}
        p["tds"] = [self._td(self.u(1000000, 4000000), self.ri(120, 900))]
        return p


def build_profiles(n, rng):
    g = Gen(rng)
    names = list(PERSONA_MIX)
    probs = np.array(list(PERSONA_MIX.values()))
    choice = rng.choice(len(names), size=n, p=probs / probs.sum())
    return [g.finalize(getattr(g, names[k])() if names[k] != "general" else g.base()) for k in choice]


def month_starts(ref, months):
    """First day of each of the `months` months before ref (oldest first)."""
    starts = []
    y, m = ref.year, ref.month
    for _ in range(months):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        starts.append(pd.Timestamp(year=y, month=m, day=1))
    return starts[::-1]


def build_macro(mstarts, rng):
    """External market / macro intelligence: 12 months of Indian macro indicators (synthetic, plausible)."""
    M = len(mstarts)
    repo = np.array([6.50] * 4 + [6.25] * 4 + [6.00] * (M - 8))
    nifty_ret = rng.normal(0.009, 0.042, M)
    nifty = 24000 * np.cumprod(1 + nifty_ret)
    cpi = np.linspace(4.9, 4.0, M) + rng.normal(0, 0.15, M)
    gsec = np.linspace(7.05, 6.55, M) + rng.normal(0, 0.04, M)
    bank_fd = repo + 0.75
    comp_fd = bank_fd + np.linspace(0.10, 0.35, M)          # competitors paying more and more
    return pd.DataFrame({
        "month": [m.strftime("%Y-%m") for m in mstarts], "repo_rate": repo.round(2),
        "cpi_inflation": cpi.round(2), "nifty_index": nifty.round(0), "nifty_return_pct": (nifty_ret * 100).round(2),
        "gsec_10y": gsec.round(2), "bank_fd_rate_1y": bank_fd.round(2), "competitor_fd_rate_1y": comp_fd.round(2),
        "unemployment_rate": (7.9 + rng.normal(0, 0.2, M)).round(2), "gdp_growth": (6.6 + rng.normal(0, 0.2, M)).round(2),
    })


def build_tables(profiles, rng, fake):
    n, M = len(profiles), config.HISTORY_MONTHS
    ref = pd.Timestamp(config.REF_DATE)
    mstarts = month_starts(config.REF_DATE, M)
    mdays = np.array([((mstarts[i + 1] if i + 1 < M else ref) - mstarts[i]).days for i in range(M)])

    macro = build_macro(mstarts, rng)
    nifty_ret = macro["nifty_return_pct"].to_numpy() / 100
    cust_rows, ext_rows, casa_rows, bal_rows, td_rows, held_rows, aum_rows = [], [], [], [], [], [], []
    for i, p in enumerate(profiles):
        cid, acc = f"C{i + 1:06d}", f"AC{i + 1:07d}"
        gender = rng.choice(["M", "F"])
        name = fake.name_male() if gender == "M" else fake.name_female()
        tier = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        tenure = int(rng.integers(0, 16))
        start = (ref - pd.DateOffset(years=tenure, days=int(rng.integers(0, 360)))).date()
        inc = p["monthly_income"]
        segment = "HNI" if inc >= 300000 else "Affluent" if inc >= 150000 else "Mass Affluent" if inc >= 60000 else "Mass"
        occ = {"salaried": ["IT Professional", "Manager", "Engineer", "Teacher", "Analyst", "Doctor", "Sales Executive"],
               "self_employed": ["Business Owner", "Consultant", "Shop Owner", "Chartered Accountant"],
               "retired": ["Retired"], "student": ["Student"]}[p["employer_type"]]
        cust_rows.append({
            "customer_id": cid, "name": name, "age": p["age"], "gender": gender,
            "city": str(rng.choice(CITIES[tier])), "city_tier": tier, "occupation": str(rng.choice(occ)),
            "employer_type": p["employer_type"], "marital_status": p["marital_status"],
            "dependants": p["dependants"], "education": str(rng.choice(["Graduate", "Post Graduate", "Professional", "Higher Secondary"])),
            "annual_income": round(inc * 12, -3), "kyc_status": p["kyc"], "segment": segment,
            "relationship_start_date": str(start), "persona": p["persona"],
        })
        emi_share = p["spend"]["emi"] / inc
        foir = min(0.95, emi_share + 0.08 * p["outside_loans"] + (0.0 if p["persona"] != "credit_stressed" else 0.12))
        ext_rows.append({
            "customer_id": cid, "cibil_score": p["cibil"], "existing_loans_outside": p["outside_loans"],
            "foir": round(foir, 3), "digital_engagement_score": p["digital"],
            "app_logins_30d": None, "app_logins_prev_30d": None, "life_event": p["life_event"],
            "property_owner": p["property_owner"], "risk_profile": p["risk"], "auto_intent_flag": p["auto_intent"],
            "complaints_90d": p["complaints"], "competitor_offer_flag": p["competitor_offer"],
        })
        prev_logins = max(1.0, rng.normal(p["digital"] / 4, 3))
        ext_rows[-1]["app_logins_prev_30d"] = int(round(prev_logins))
        ext_rows[-1]["app_logins_30d"] = int(max(0, round(prev_logins * (1 + p["login_drop"]))))
        # investments: monthly AUM path = market return on the equity/debt mix + SIP inflows - redemptions
        if p["aum"] > 0:
            val, eq, sip = p["aum"], p["eq_share"], p["spend"]["investment"]
            for m in range(M):
                flow = sip - (val * p["aum_redeem"] if p["aum_redeem"] and m >= M - 4 else 0.0)
                val = max(0.0, val * (eq * (1 + nifty_ret[m]) + (1 - eq) * 1.0058) + flow)
                aum_rows.append({"customer_id": cid, "month": mstarts[m].strftime("%Y-%m"), "aum": round(val),
                                 "equity_value": round(val * eq), "debt_value": round(val * (1 - eq)),
                                 "net_flow": round(flow)})
        # balance history (monthly average balance)
        ramp = np.clip((np.arange(M) - 5) / 6, 0, 1)
        bal = p["balance"] * (1 + p["bal_trend"] * ramp) * rng.lognormal(0, 0.05, M)
        for m in range(M):
            bal_rows.append({"account_id": acc, "month": mstarts[m].strftime("%Y-%m"), "avg_balance": round(bal[m], 2)})
        casa_rows.append({
            "account_id": acc, "customer_id": cid,
            "type": "current" if p["employer_type"] == "self_employed" else "savings",
            "open_date": str(start), "current_balance": round(bal[-1] * rng.lognormal(0, 0.03), 2),
            "avg_monthly_balance_3m": round(bal[-3:].mean(), 2), "avg_monthly_balance_6m": round(bal[-6:].mean(), 2),
            "avg_monthly_balance_12m": round(bal.mean(), 2),
            "salary_credit_flag": int(p["employer_type"] == "salaried"),
            "min_balance_breaches": int((bal < 10000).sum()),
        })
        for k, td in enumerate(p["tds"]):
            maturity = ref + pd.Timedelta(days=td["days"])
            tstart = maturity - pd.DateOffset(months=td["tenure"])
            td_rows.append({"td_id": f"TD{i + 1:06d}{k}", "customer_id": cid, "principal": td["principal"],
                            "rate": td["rate"], "tenure_months": td["tenure"], "start_date": str(tstart.date()),
                            "maturity_date": str(maturity.date()), "auto_renew": int(rng.random() < 0.3),
                            "premature_withdrawals": int(rng.random() < 0.05)})
        for code in sorted(p["held"]):
            limit = {"CC": inc * 2, "PREMIUM_CC": inc * 4, "PERSONAL_LOAN": inc * 10, "HOME_LOAN": inc * 60,
                     "CAR_LOAN": inc * 8, "MF_SIP": p["spend"]["investment"] or 5000, "HEALTH_INS": 1000000,
                     "RD": 5000}.get(code, 0)
            held_rows.append({"customer_id": cid, "product_code": code,
                              "open_date": str((ref - pd.Timedelta(days=int(rng.integers(30, 2000)))).date()),
                              "status": "active", "limit_or_amount": round(limit, -2)})

    txns = build_transactions(profiles, rng, mstarts, mdays)
    aum = pd.DataFrame(aum_rows, columns=["customer_id", "month", "aum", "equity_value", "debt_value", "net_flow"])
    return (pd.DataFrame(cust_rows), pd.DataFrame(casa_rows), pd.DataFrame(bal_rows), pd.DataFrame(td_rows),
            txns, pd.DataFrame(held_rows), pd.DataFrame(ext_rows), aum, macro)


def build_transactions(profiles, rng, mstarts, mdays):
    """Vectorised transaction generation: spend[customer, category, month] split into individual debits."""
    n, C, M = len(profiles), len(CATS), len(mstarts)
    base = np.array([[p["spend"][c] for c in CATS] for p in profiles])          # (n, C)
    trend = np.array([[p["trend"][c] for c in CATS] for p in profiles])
    ramp = np.clip((np.arange(M) - 5) / 6, 0, 1)                                 # flat, then ramps up
    S = base[:, :, None] * (1 + trend[:, :, None] * ramp[None, None, :]) * rng.lognormal(0, 0.15, (n, C, M))
    freq = np.array([1 if c in FIXED_CATS else FREQ[c] for c in CATS])
    counts = np.where(S > 1, np.maximum(1, rng.poisson(np.broadcast_to(freq[None, :, None], S.shape))), 0)
    counts[:, [CI[c] for c in FIXED_CATS], :] = np.minimum(counts[:, [CI[c] for c in FIXED_CATS], :], 1)

    gi, gc, gm = np.nonzero(counts)
    gcount = counts[gi, gc, gm]
    idx = np.repeat(np.arange(len(gi)), gcount)
    w = rng.gamma(2.0, size=len(idx))
    wsum = np.bincount(idx, weights=w)
    amount = np.round(S[gi, gc, gm][idx] * w / wsum[idx], 2)
    cust, cat, mon = gi[idx], gc[idx], gm[idx]
    day = np.where(np.isin(cat, [CI["rent"], CI["emi"]]), rng.integers(1, 6, len(idx)),
                   (rng.random(len(idx)) * mdays[mon]).astype(int))
    debits = pd.DataFrame({"cust": cust, "cat": cat, "mon": mon, "day": day, "amount": amount, "dr_cr": "DR"})

    # One-off large payments (e.g. wedding, medical) in month M-2
    big = [i for i, p in enumerate(profiles) if p["large_debit"]]
    if big:
        debits = pd.concat([debits, pd.DataFrame({
            "cust": big, "cat": CI["transfer"], "mon": M - 2, "day": rng.integers(0, 25, len(big)),
            "amount": [round(profiles[i]["monthly_income"] * rng.uniform(1.6, 3.0), 2) for i in big], "dr_cr": "DR"})])

    # Credits: salary / pension / business income + quarterly interest
    rows = []
    for i, p in enumerate(profiles):
        inc, emp = p["monthly_income"], p["employer_type"]
        for m in range(M):
            mult = 1 + (p["salary_growth"] if m >= M - 3 else 0.0)
            if emp in ("salaried", "retired", "student"):
                kind = {"salaried": "salary", "retired": "pension", "student": "stipend"}[emp]
                if p.get("salary_stop") and m >= M - 2:      # salary now credited to another bank
                    continue
                rows.append((i, kind, m, 0, round(inc * mult * rng.uniform(0.98, 1.02), 2)))
            else:
                k = int(rng.integers(3, 8))
                parts = rng.dirichlet(np.ones(k)) * inc * rng.uniform(0.8, 1.2)
                rows += [(i, "business_income", m, int(rng.integers(0, 28)), round(a, 2)) for a in parts]
            if m % 3 == 2:
                rows.append((i, "interest", m, int(mdays[m]) - 1, round(p["balance"] * 0.027 / 4, 2)))
    credits = pd.DataFrame(rows, columns=["cust", "kind", "mon", "day", "amount"])

    # Assemble final frame
    cat_names = np.array(CATS)
    debits["mcc_category"] = cat_names[debits["cat"].to_numpy()]
    credits["mcc_category"] = credits["kind"]
    credits["dr_cr"] = "CR"
    df = pd.concat([debits.drop(columns="cat"), credits.drop(columns="kind")], ignore_index=True)
    starts = np.array(mstarts, dtype="datetime64[D]")
    df["date"] = (starts[df["mon"].to_numpy()] + df["day"].to_numpy().astype("timedelta64[D]")).astype(str)
    df["account_id"] = "AC" + (df["cust"] + 1).astype(str).str.zfill(7)

    ch = np.empty(len(df), dtype=object)
    mer = np.empty(len(df), dtype=object)
    for cat, (chs, ps) in CHANNELS.items():
        mask = (df["mcc_category"] == cat).to_numpy()
        ch[mask] = rng.choice(chs, size=mask.sum(), p=ps)
        mer[mask] = rng.choice(MERCHANTS[cat], size=mask.sum())
    cmask = (df["dr_cr"] == "CR").to_numpy()
    ch[cmask] = "NEFT"
    mer[cmask] = df.loc[cmask, "mcc_category"].str.replace("_", " ").str.title().to_numpy()
    df["channel"], df["merchant"] = ch, mer
    df = df.sort_values(["account_id", "date"]).reset_index(drop=True)
    df["txn_id"] = "T" + (df.index + 1).astype(str).str.zfill(9)
    return df[["txn_id", "account_id", "date", "amount", "dr_cr", "channel", "mcc_category", "merchant"]]


def build_monthly_flows(txns, casa):
    t = txns.merge(casa[["account_id", "customer_id"]], on="account_id")
    t["month"] = t["date"].str[:7]
    g = t.pivot_table(index=["customer_id", "month"], columns="dr_cr", values="amount", aggfunc="sum", fill_value=0)
    g = g.rename(columns={"CR": "inflow", "DR": "outflow"}).reset_index()
    g["net_flow"] = g["inflow"] - g["outflow"]
    return g[["customer_id", "month", "inflow", "outflow", "net_flow"]].round(0)


def add_twin_features(f, txns, casa, tds, held, aum, flows):
    """Digital-twin features: attrition signals, wealth (AUM), flows and profitability."""
    ms = month_starts(config.REF_DATE, config.HISTORY_MONTHS)
    t = txns[txns["mcc_category"] == "salary"].merge(casa[["account_id", "customer_id"]], on="account_id")
    t["date"] = pd.to_datetime(t["date"])
    recent = t[t["date"] >= ms[-2]].groupby("customer_id").size()
    earlier = t[(t["date"] >= ms[-6]) & (t["date"] < ms[-3])].groupby("customer_id").size()
    f["salary_stopped_flag"] = ((f["customer_id"].map(earlier).fillna(0) >= 2) &
                                (f["customer_id"].map(recent).fillna(0) == 0)).astype(int)
    f["login_drop_pct"] = ((f["app_logins_30d"] / f["app_logins_prev_30d"].clip(lower=1) - 1) * 100).round(1)
    f["td_premature_flag"] = f["customer_id"].isin(tds.loc[tds["premature_withdrawals"] > 0, "customer_id"]).astype(int)

    a = aum.sort_values(["customer_id", "month"])
    last = a.groupby("customer_id").tail(1).set_index("customer_id")
    ago3 = a.groupby("customer_id").nth(-4).set_index("customer_id")
    f["aum_current"] = f["customer_id"].map(last["aum"]).fillna(0)
    f["aum_equity_share"] = (f["customer_id"].map(last["equity_value"]).fillna(0)
                             / f["aum_current"].replace(0, np.nan)).fillna(0).round(3)
    a3 = f["customer_id"].map(ago3["aum"])
    f["aum_change_3m_pct"] = ((f["aum_current"] / a3 - 1) * 100).replace([np.inf, -np.inf], np.nan).fillna(0).round(1)
    recent_aum = a[a["month"] >= ms[-3].strftime("%Y-%m")]
    f["aum_net_flow_3m"] = f["customer_id"].map(recent_aum.groupby("customer_id")["net_flow"].sum()).fillna(0)

    fl = flows[flows["month"] >= ms[-3].strftime("%Y-%m")].groupby("customer_id")[["inflow", "outflow", "net_flow"]].mean()
    f["avg_inflow_3m"] = f["customer_id"].map(fl["inflow"]).fillna(0).round(0)
    f["avg_outflow_3m"] = f["customer_id"].map(fl["outflow"]).fillna(0).round(0)
    f["avg_net_flow_3m"] = f["customer_id"].map(fl["net_flow"]).fillna(0).round(0)

    # profitability (monthly, INR): spreads on balances + fee income - cost to serve
    loans = held[held["product_code"].isin(["PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN"])].groupby("customer_id")["limit_or_amount"].sum()
    loan_bal = f["customer_id"].map(loans).fillna(0) * 0.7
    card_spend = (f["spend_travel"] + f["spend_dining"] + f["spend_shopping"] + f["spend_fuel"]) * 0.6 * f["has_credit_card"]
    f["loan_outstanding"] = loan_bal.round(0)
    f["monthly_revenue"] = (f["casa_balance"] * 0.030 / 12 + f["td_total"] * 0.015 / 12 + f["aum_current"] * 0.0075 / 12
                            + card_spend * 0.015 + loan_bal * 0.025 / 12 + 400 * f["has_insurance"]).round(0)
    f["cost_to_serve"] = (120 + 40 * f["product_count"]).astype(float)
    f["monthly_profit"] = (f["monthly_revenue"] - f["cost_to_serve"]).round(0)
    f["annual_profit"] = (f["monthly_profit"] * 12).round(0)
    f["total_relationship_value"] = (f["casa_balance"] + f["td_total"] + f["aum_current"]).round(0)
    return f


def build_outcomes(f, profiles, rng):
    """Historical outcome labels (did the customer churn in the following 3 months?) - the training target a
    bank would have from past cohorts. Driven by observable signals plus hidden per-customer noise."""
    bias = np.array([p["churn_bias"] for p in profiles])
    logit = (-3.6 + 2.2 * f["salary_stopped_flag"] + 0.03 * (-f["balance_trend_pct"]).clip(0, 70)
             + 0.45 * f["complaints_90d"] + 0.02 * (-f["login_drop_pct"]).clip(0, 100)
             + 0.9 * f["competitor_offer_flag"] + 0.6 * f["td_premature_flag"] - 0.05 * f["tenure_years"]
             - 0.2 * f["product_count"] + 0.02 * (-f["aum_change_3m_pct"]).clip(0, 60) + bias)
    prob = 1 / (1 + np.exp(-logit))
    return pd.DataFrame({"customer_id": f["customer_id"], "churned_next_3m": (rng.random(len(f)) < prob).astype(int)})


def build_customer_360(cust, casa, bal, tds, txns, held, ext):
    """Roll raw tables into one feature row per customer (the RAG 'document')."""
    ref = pd.Timestamp(config.REF_DATE)
    t = txns.merge(casa[["account_id", "customer_id"]], on="account_id")
    t["date"] = pd.to_datetime(t["date"])
    ms = month_starts(config.REF_DATE, config.HISTORY_MONTHS)
    m3, m6, m9 = ms[-3], ms[-6], ms[-9]          # calendar-month windows: last 3, prior 3, months 4-9 back
    last3, prev3 = t[t["date"] >= m3], t[(t["date"] >= m6) & (t["date"] < m3)]
    d3, dp = last3[last3["dr_cr"] == "DR"], prev3[prev3["dr_cr"] == "DR"]

    f = cust.drop(columns=["persona", "name"]).copy()
    f["monthly_income"] = (f["annual_income"] / 12).round(0)
    f["tenure_years"] = ((ref - pd.to_datetime(f["relationship_start_date"])).dt.days // 365).astype(int)

    spend = d3.pivot_table(index="customer_id", columns="mcc_category", values="amount", aggfunc="sum").div(3)
    for c in CATS:
        f[f"spend_{c}"] = f["customer_id"].map(spend[c] if c in spend else {}).fillna(0).round(0)
    f["total_monthly_debit"] = f["customer_id"].map(d3.groupby("customer_id")["amount"].sum() / 3).fillna(0).round(0)
    inflow3 = last3[last3["dr_cr"] == "CR"].groupby("customer_id")["amount"].sum() / 3
    f["monthly_inflow"] = f["customer_id"].map(inflow3).fillna(0).round(0)
    f["savings_rate"] = ((f["monthly_inflow"] - f["total_monthly_debit"]) / f["monthly_inflow"].replace(0, np.nan)).fillna(0).round(3)

    def trend(cur, prev):
        c, p = cur.groupby("customer_id")["amount"].sum(), prev.groupby("customer_id")["amount"].sum()
        return ((c / p - 1) * 100).replace([np.inf, -np.inf], np.nan)

    f["spend_trend_pct"] = f["customer_id"].map(trend(d3, dp)).fillna(0).round(1)
    f["spend_trend_travel_pct"] = f["customer_id"].map(
        trend(d3[d3["mcc_category"] == "travel"], dp[dp["mcc_category"] == "travel"])).fillna(0).round(1)
    sal = t[t["mcc_category"] == "salary"]
    sal_now = sal[sal["date"] >= m3].groupby("customer_id")["amount"].mean()
    sal_before = sal[(sal["date"] >= m9) & (sal["date"] < m3)].groupby("customer_id")["amount"].mean()
    f["salary_amount"] = f["customer_id"].map(sal_now).fillna(0).round(0)
    f["salary_growth_pct"] = f["customer_id"].map((sal_now / sal_before - 1) * 100).fillna(0).round(1)
    f["max_single_debit"] = f["customer_id"].map(d3.groupby("customer_id")["amount"].max()).fillna(0).round(0)
    f["large_debit_flag"] = (f["max_single_debit"] >= 1.5 * f["monthly_income"]).astype(int)

    c = casa.set_index("customer_id")
    f["casa_balance"] = f["customer_id"].map(c["current_balance"]).round(0)
    f["amb_3m"] = f["customer_id"].map(c["avg_monthly_balance_3m"]).round(0)
    f["amb_12m"] = f["customer_id"].map(c["avg_monthly_balance_12m"]).round(0)
    f["salary_credit_flag"] = f["customer_id"].map(c["salary_credit_flag"]).astype(int)
    b = bal.merge(casa[["account_id", "customer_id"]], on="account_id").sort_values("month")
    g = b.groupby("customer_id")["avg_balance"]
    bt = (g.apply(lambda s: s.iloc[-3:].mean()) / g.apply(lambda s: s.iloc[-6:-3].mean()) - 1) * 100
    f["balance_trend_pct"] = f["customer_id"].map(bt).fillna(0).round(1)

    active = tds.copy()
    active["days"] = (pd.to_datetime(active["maturity_date"]) - ref).dt.days
    active = active[active["days"] >= 0]
    f["td_total"] = f["customer_id"].map(active.groupby("customer_id")["principal"].sum()).fillna(0)
    f["td_count"] = f["customer_id"].map(active.groupby("customer_id").size()).fillna(0).astype(int)
    nearest = active.sort_values("days").groupby("customer_id").first()
    f["days_to_td_maturity"] = f["customer_id"].map(nearest["days"]).fillna(9999).astype(int)
    f["td_maturing_amount"] = f["customer_id"].map(nearest["principal"]).fillna(0)
    f["td_share"] = (f["td_total"] / (f["td_total"] + f["casa_balance"]).replace(0, np.nan)).fillna(0).round(3)
    f["total_relationship_value"] = (f["casa_balance"] + f["td_total"]).round(0)
    f["idle_balance"] = (f["amb_3m"] - 3 * f["total_monthly_debit"]).clip(lower=0).round(0)

    hp = held.groupby("customer_id")["product_code"].apply(set)
    has = lambda codes: f["customer_id"].map(lambda x: int(bool(hp.get(x, set()) & set(codes))))  # noqa: E731
    f["has_credit_card"] = has(["CC", "PREMIUM_CC"])
    f["has_premium_card"] = has(["PREMIUM_CC"])
    f["has_personal_loan"] = has(["PERSONAL_LOAN"])
    f["has_home_loan"] = has(["HOME_LOAN"])
    f["has_car_loan"] = has(["CAR_LOAN"])
    f["has_sip"] = has(["MF_SIP"])
    f["has_insurance"] = has(["HEALTH_INS"])
    f["has_rd"] = has(["RD"])
    f["is_priority"] = has(["PRIORITY"])
    f["product_count"] = f["customer_id"].map(hp.apply(len)).fillna(0).astype(int) + 1 + (f["td_count"] > 0).astype(int)

    f = f.merge(ext, on="customer_id")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=config.N_CUSTOMERS)
    ap.add_argument("--db", default=str(config.DB_PATH))
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(config.SEED)
    fake = Faker("en_IN")
    Faker.seed(config.SEED)

    profiles = build_profiles(args.n, rng)
    cust, casa, bal, tds, txns, held, ext, aum, macro = build_tables(profiles, rng, fake)
    flows = build_monthly_flows(txns, casa)
    c360 = build_customer_360(cust, casa, bal, tds, txns, held, ext)
    c360 = add_twin_features(c360, txns, casa, tds, held, aum, flows)
    outcomes = build_outcomes(c360, profiles, rng)

    db = Path(args.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    with sqlite3.connect(db) as con:
        for name, df in [("customers", cust), ("casa_accounts", casa), ("balance_history", bal),
                         ("term_deposits", tds), ("transactions", txns), ("products_held", held),
                         ("external_features", ext), ("investments", aum), ("monthly_flows", flows),
                         ("macro_indicators", macro), ("outcomes", outcomes), ("customer_360", c360)]:
            df.to_sql(name, con, index=False, chunksize=50000)
        con.executescript("""
            CREATE INDEX ix_txn_acc_date ON transactions(account_id, date);
            CREATE INDEX ix_casa_cust ON casa_accounts(customer_id);
            CREATE INDEX ix_td_cust ON term_deposits(customer_id);
            CREATE INDEX ix_held_cust ON products_held(customer_id);
            CREATE UNIQUE INDEX ix_c360 ON customer_360(customer_id);
            CREATE UNIQUE INDEX ix_cust ON customers(customer_id);
            CREATE INDEX ix_inv_cust ON investments(customer_id);
            CREATE INDEX ix_flow_cust ON monthly_flows(customer_id);
        """)
    print(f"Wrote {db} in {time.time() - t0:.1f}s: {len(cust)} customers, {len(txns):,} transactions, "
          f"{len(tds)} TDs, {len(held)} products held, {aum['customer_id'].nunique()} investors, "
          f"churn rate {outcomes['churned_next_3m'].mean():.1%}")
    print(cust["persona"].value_counts().to_string())


if __name__ == "__main__":
    main()
