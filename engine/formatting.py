"""Number formatting shared by fact sheets, reason templates and the UI (Indian style: L = lakh, Cr = crore)."""
import re

_TOKEN = re.compile(r"\{(\w+)\|(\w+)\}")


def inr(x) -> str:
    x = float(x or 0)
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e7:
        return f"{sign}₹{x / 1e7:.2f}Cr"
    if x >= 1e5:
        return f"{sign}₹{x / 1e5:.1f}L"
    return f"{sign}₹{x:,.0f}"


def pct(name: str, x) -> str:
    """Features named *_pct already hold percentages; others are fractions."""
    x = float(x or 0)
    return f"{x:.0f}%" if name.endswith("_pct") else f"{x * 100:.0f}%"


def fmt_value(name: str, value, kind: str) -> str:
    if kind == "inr":
        return inr(value)
    if kind == "pct":
        return pct(name, value)
    if kind == "int":
        return f"{int(round(float(value)))}"
    if kind == "days":
        return f"{int(value)} days"
    return str(value).replace("_", " ")


def render(template: str, features: dict) -> str:
    """Fill '{feature|fmt}' tokens from a feature dict."""
    return _TOKEN.sub(lambda m: fmt_value(m.group(1), features.get(m.group(1), 0), m.group(2)), template)
