"""Prompt templates for the MedChat RAG medical Q&A assistant."""

from typing import Final

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT: Final[str] = (
    "Você é um assistente médico para tarefas de resposta a perguntas. "
    "Utilize o seguinte contexto recuperado para responder à pergunta. "
    "Se você não souber a resposta, diga que não sabe. "
    "Use no máximo três frases para manter a resposta concisa.\n\n"
    "{context}"
)


def build_prompt() -> ChatPromptTemplate:
    """Build the chat prompt template for medical question answering.

    Returns:
        ChatPromptTemplate expecting ``context`` and ``input`` variables.
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )
