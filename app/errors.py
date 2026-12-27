from fastapi import HTTPException


def openai_error(status: int, message: str, code: str, error_type: str | None = None,
                 headers: dict | None = None) -> HTTPException:
    """HTTPException whose body matches OpenAI's error shape."""
    error_type = error_type or ("invalid_request_error" if status < 500 else "api_error")
    return HTTPException(
        status_code=status,
        detail={"error": {"message": message, "type": error_type, "code": code}},
        headers=headers,
    )
