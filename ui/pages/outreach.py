"""Outreach Studio: generate a personalised WhatsApp / email / call script for a customer + product."""
import streamlit as st

from engine import outreach
from ui import state
from ui.theme import esc, hero, pills, section

hero("Outreach Studio", "From insight to message in one click",
     "Personalised, compliant outreach drafted from the customer's data - edit, copy, send.")

opts = state.customer_options()
ids = opts["customer_id"].tolist()
labels = [f"{r.customer_id} · {r.name} · {r.city}" for r in opts.itertuples()]
target = st.session_state.get("outreach_target")
cur = (target or (st.session_state["cid"], None))[0]

left, right = st.columns([2, 3], gap="large")
with left, st.container(border=True):
    section("Who and what")
    choice = st.selectbox("Customer", labels, index=ids.index(cur) if cur in ids else None,
                          placeholder="Choose a customer")
    if choice is None:
        st.stop()
    cid = choice.split(" · ")[0]
    ctx = state.retriever().get_context(cid)
    scored = [s for s in state.scorer().score_all(ctx.features) if s.eligible]
    if not scored:
        st.warning("This customer is not eligible for any product.")
        st.stop()
    codes = [s.code for s in scored]
    want = target[1] if target and target[0] == cid and target[1] in codes else codes[0]
    sp = scored[st.selectbox("Product", range(len(scored)), index=codes.index(want),
                             format_func=lambda i: f"{scored[i].name}  ·  score {scored[i].score}")]
    section("Format")
    channel = st.segmented_control("Channel", list(outreach.CHANNELS), default="WhatsApp",
                                   label_visibility="collapsed") or "WhatsApp"
    c1, c2 = st.columns(2)
    language = c1.selectbox("Language", outreach.LANGUAGES)
    tone = c2.selectbox("Tone", outreach.TONES)
    rm = st.text_input("Your name (signs the message)", value=st.session_state.get("rm_name", "Priya Sharma"))
    st.session_state["rm_name"] = rm
    go = st.button("Generate draft", type="primary", icon=":material/auto_awesome:", width="stretch")
    st.markdown(pills([(r, "grey") for r in sp.reasons[:3]]), unsafe_allow_html=True)

with right:
    key = f"draft|{cid}|{sp.code}|{channel}|{language}|{tone}|{rm}"
    if go:
        with st.spinner("Drafting..."):
            st.session_state[key] = outreach.draft(state.text_llm(), ctx, sp, channel, language, tone, rm)
    with st.container(border=True):
        if key not in st.session_state:
            st.markdown(f"**{esc(sp.name)}** for **{esc(ctx.profile['name'])}**")
            st.caption("Choose a channel, language and tone, then generate. Internal data such as credit score and "
                       "propensity scores is never mentioned to the customer.")
        else:
            text, mode = st.session_state[key]
            section(f"{channel} draft · {language} · {tone} · {'AI' if mode == 'llm' else 'template'}")
            edited = st.text_area("Draft", value=text, height=380, label_visibility="collapsed")
            a, b = st.columns(2)
            a.download_button("Download .txt", edited.encode("utf-8"), f"{cid}_{sp.code}_{channel}.txt".replace(" ", "_"),
                              icon=":material/download:", width="stretch")
            if b.button("Regenerate", icon=":material/refresh:", width="stretch"):
                with st.spinner("Drafting..."):
                    st.session_state[key] = outreach.draft(state.text_llm(), ctx, sp, channel, language, tone, rm)
                st.rerun()
            st.caption("Copy: hover over the code block below and use the copy icon.")
            st.code(edited, language="text", wrap_lines=True)
