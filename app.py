"""Interfaz web de llm-compare."""

import os

import streamlit as st

# En Streamlit Cloud las keys vienen de st.secrets; en local, del entorno o de .env
try:
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY", "APP_PASSWORD"):
        if key in st.secrets:
            os.environ.setdefault(key, st.secrets[key])
except Exception:
    pass

from llm_compare.compare import ask_all  # noqa: E402
from llm_compare.judge import judge  # noqa: E402
from llm_compare.providers import get_judge, get_models, get_synthesizer  # noqa: E402
from llm_compare.synthesizer import synthesize  # noqa: E402

st.set_page_config(page_title="llm-compare", page_icon="⚖️", layout="wide")
st.title("⚖️ llm-compare")
st.caption(
    "La misma pregunta a varios LLMs, un juez que califica cada respuesta "
    "y una respuesta final con lo mejor de cada uno."
)

# Contraseña simple: el link es público y las keys son tuyas
password = os.environ.get("APP_PASSWORD")
if password and st.text_input("Contraseña", type="password") != password:
    st.stop()

question = st.text_area(
    "Tu pregunta", placeholder="¿Qué es lo mejor para quemar grasa?"
)

if st.button("Comparar", type="primary") and question.strip():
    with st.spinner("Consultando modelos..."):
        answers = list(ask_all(question, get_models()))

    st.subheader("Respuestas")
    tabs = st.tabs([f"{a.model} ({a.seconds:.1f}s)" for a in answers])
    for tab, a in zip(tabs, answers):
        with tab:
            if a.error:
                st.error(a.error)
            else:
                st.markdown(a.answer)

    if sum(1 for a in answers if not a.error) < 2:
        st.warning("Se necesitan al menos 2 respuestas válidas para juzgar.")
        st.stop()

    with st.spinner("El juez está evaluando..."):
        verdict, names = judge(question, answers, get_judge())

    st.subheader("Veredicto del juez")
    rows = [
        {
            "Modelo": names.get(s.label, s.label),
            "Precisión": s.accuracy,
            "Completitud": s.completeness,
            "Claridad": s.clarity,
            "Total": s.accuracy + s.completeness + s.clarity,
            "Problemas": s.issues,
        }
        for s in verdict.scores
    ]
    st.dataframe(sorted(rows, key=lambda r: r["Total"], reverse=True), hide_index=True)
    st.success(f"Ganador: {names.get(verdict.winner, verdict.winner)}")

    with st.spinner("Sintetizando la respuesta final..."):
        try:
            final = synthesize(question, answers, verdict, names, get_synthesizer())
            st.subheader("Respuesta final (lo mejor de cada modelo)")
            st.markdown(final)
        except Exception as e:
            st.warning(f"No se pudo sintetizar la respuesta final: {e}")
