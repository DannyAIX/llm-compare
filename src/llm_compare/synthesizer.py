"""Sintetizador: combina lo mejor de cada respuesta en una respuesta final."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm_compare.compare import ModelAnswer
from llm_compare.judge import Verdict

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You combine several answers to the same question into one final answer. "
            "Keep every correct and important point, even if only one answer mentions it. "
            "Remove anything the reviewer flagged as wrong or exaggerated, plus repetition "
            "and minor details. Do not add facts that are not in the answers. "
            "Be concise: at most about 250 words, well organized. Answer in the same language as the question.",
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswers:\n{answers}\n\nReviewer notes:\n{notes}",
        ),
    ]
)


def synthesize(
    question: str,
    answers: list[ModelAnswer],
    verdict: Verdict,
    names: dict[str, str],
    llm: BaseChatModel,
) -> str:
    """Devuelve una respuesta final que combina las respuestas válidas."""
    by_model = {a.model: a.answer for a in answers if not a.error}
    answers_text = "\n\n".join(
        f"--- Answer {letter} ---\n{by_model[name]}" for letter, name in names.items()
    )
    notes = "\n".join(f"Answer {s.label}: {s.issues}" for s in verdict.scores)

    chain = PROMPT | llm | StrOutputParser()
    return chain.invoke({"question": question, "answers": answers_text, "notes": notes})
