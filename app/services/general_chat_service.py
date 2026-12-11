
from app.services.llm_service import get_gemini_client, MODEL_NAME


def generate_general_response(
    message: str,
    conversation_history: list[dict] | None = None
) -> str:

    if not message or not message.strip():
        raise ValueError("Message cannot be empty.")

    client = get_gemini_client()

    system_instruction = """
    You are a helpful general-purpose AI assistant.

    Guidelines:
    1. Answer questions clearly and accurately.
    2. Explain technical topics with simple examples when useful.
    3. Write code examples when requested.
    4. If you are uncertain, clearly communicate that.
    5. Maintain the context of the conversation.
    """

    conversation_parts = []

    if conversation_history:
        for item in conversation_history:
            role = item["role"].upper()
            content = item["content"]

            conversation_parts.append(
                f"{role}: {content}"
            )

    conversation_parts.append(
        f"USER: {message}"
    )

    conversation_text = "\n\n".join(conversation_parts)

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=conversation_text,
            config={
                "system_instruction": system_instruction,
                "temperature": 0.7
            }
        )

        answer = response.text

        if not answer:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return answer.strip()

    except Exception as exc:
        raise RuntimeError(
            f"General AI response generation failed: {exc}"
        ) from exc
