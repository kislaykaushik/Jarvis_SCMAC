"""Outreach Studio: personalised WhatsApp / email / call-script drafts for a customer + product."""
from typing import Optional, Tuple

from engine.llm import LLMError, LLMProvider
from engine.retriever import CustomerContext
from engine.scorer import ScoredProduct

CHANNELS = {
    "WhatsApp": "A WhatsApp message under 80 words. Friendly, 1-2 emojis at most, end with a clear call to action "
                "and the line 'Reply STOP to opt out.'",
    "Email": "An email with a 'Subject:' line, a short greeting, 3 short paragraphs (under 160 words total), "
             "and a sign-off from the relationship manager.",
    "Call script": "A phone call script for the relationship manager: opener, 2-3 discovery questions, the pitch "
                   "in 2-3 sentences, answers to 2 likely objections, and a closing ask. Use short labelled sections.",
}
LANGUAGES = ["English", "Hindi", "Hinglish"]
TONES = ["Warm", "Professional", "Concise"]

SYSTEM = """You write customer outreach for relationship managers at an Indian retail bank.
Rules:
- Personalise using only the customer facts given; never invent numbers or facts.
- Never mention internal data the customer did not share with us directly: credit score (CIBIL), FOIR, risk scores, propensity scores, "external signals", browsing or intent data, or that they were "selected by a model".
- Talk about the customer's needs in natural terms (e.g. "you travel often"), not raw transaction figures.
- Do not promise approval, specific rates or returns. Mention that terms and eligibility apply.
- Write in the requested language and tone. Hindi = Devanagari script; Hinglish = Hindi in Latin script mixed with English.
Return only the message text."""


def build_prompt(ctx: CustomerContext, sp: ScoredProduct, channel: str, language: str, tone: str,
                 rm_name: str) -> str:
    p = sp.product
    return (f"CUSTOMER\nName: {ctx.profile['name']}\n{ctx.fact_sheet}\n\n"
            f"PRODUCT: {p['name']}\nDescription: {p['description']}\nBenefits: {'; '.join(p['benefits'])}\n"
            f"Fees: {p['fees']}\nWhy it fits this customer (internal, do not quote raw figures): {'; '.join(sp.reasons)}\n\n"
            f"FORMAT: {CHANNELS[channel]}\nLANGUAGE: {language}\nTONE: {tone}\n"
            f"Relationship manager name: {rm_name}")


def template(ctx: CustomerContext, sp: ScoredProduct, channel: str, rm_name: str) -> str:
    first = str(ctx.profile["name"]).split()[0]
    p = sp.product
    b1, b2 = p["benefits"][0], p["benefits"][1]
    if channel == "WhatsApp":
        return (f"Hi {first}, this is {rm_name} from your bank. Based on how you bank with us, I think our "
                f"{p['name']} could be a great fit: {b1.lower()} and {b2.lower()}. Can I share details or call you "
                f"at a convenient time? T&C apply.\nReply STOP to opt out.")
    if channel == "Email":
        return (f"Subject: {p['name']} - picked for you\n\nDear {first},\n\n{p['description']}\n\n"
                f"Highlights: {'; '.join(p['benefits'][:3])}. {p['fees']}.\n\n"
                f"I'd be happy to walk you through it at your convenience. Terms and eligibility apply.\n\n"
                f"Warm regards,\n{rm_name}\nRelationship Manager")
    return (f"OPENER\nHi {first}, this is {rm_name}, your relationship manager. Is this a good time for two minutes?\n\n"
            f"DISCOVERY\n- How are your current banking needs evolving?\n- Anything you are planning for in the next "
            f"few months?\n\nPITCH\nOur {p['name']} offers {b1.lower()} and {b2.lower()}. {p['description']}\n\n"
            f"OBJECTIONS\n- \"What does it cost?\" {p['fees']}.\n- \"I'll think about it.\" Happy to send details on "
            f"WhatsApp so you can review at leisure.\n\nCLOSE\nShall I {p['next_step'].lower()}?")


def draft(llm: Optional[LLMProvider], ctx: CustomerContext, sp: ScoredProduct, channel: str = "WhatsApp",
          language: str = "English", tone: str = "Warm", rm_name: str = "Your Relationship Manager") -> Tuple[str, str]:
    """Returns (text, mode). Falls back to an English template without an LLM or on error."""
    if llm is not None:
        try:
            text = llm.complete(SYSTEM, build_prompt(ctx, sp, channel, language, tone, rm_name))
            if text:
                return text, "llm"
        except LLMError as e:
            return template(ctx, sp, channel, rm_name) + f"\n\n[LLM unavailable: {e}]", "offline"
    return template(ctx, sp, channel, rm_name), "offline"
