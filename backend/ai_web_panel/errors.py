"""Структурированные ошибки API и воркеров."""


class PanelError(Exception):
    """Понятная ошибка без раскрытия внутренних деталей."""

    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

    def payload(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


VoiceError = PanelError
