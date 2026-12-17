
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# Create Gemini client only once
@lru_cache(maxsize=1)
def get_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing from .env"
        )

    return genai.Client(api_key=api_key)


# Generate answer using Gemini
def generate_answer(question: str, context: str) -> str:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        raise ValueError("Context cannot be empty.")

    client = get_gemini_client()

    system_instruction = """
    You are an AI assistant that answers questions
    based only on uploaded PDF documents.

    Rules:
    1. Use only the provided document context.
    2. Do not invent information.
    3. If the answer is unavailable, say:
       The answer was not found in the uploaded documents.
    4. Give clear and simple answers.
    """

    prompt = f"""
    Question:
    {question}

    Document Context:
    {context}
    """

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "system_instruction": system_instruction,
                "temperature": 0.2
            }
        )

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return answer.strip()

    except errors.APIError as exc:
        raise RuntimeError(
            f"Gemini API error: {exc}"
        ) from exc
