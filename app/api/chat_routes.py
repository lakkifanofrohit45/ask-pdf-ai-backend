
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.general_chat_service import (
    generate_general_response
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/chat",
    tags=["General AI Chat"]
)


class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=8000
    )


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=8000
    )

    conversation_history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20
    )


class ChatResponse(BaseModel):

    answer: str


@router.post("", response_model=ChatResponse)
def chat_with_ai(request: ChatRequest):

    try:

        history = [
            {
                "role": item.role,
                "content": item.content
            }
            for item in request.conversation_history
        ]

        answer = generate_general_response(
            message=request.message,
            conversation_history=history
        )

        return ChatResponse(
            answer=answer
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:

        logger.exception(
            "General AI chat request failed"
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to generate AI response."
        )
