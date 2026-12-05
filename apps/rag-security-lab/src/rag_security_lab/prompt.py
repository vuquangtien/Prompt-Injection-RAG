"""Fixed, versioned prompt format for the NoDefense baseline."""
from __future__ import annotations

from .config import LabConfig
from .context import ContextBuildResult
from .models import ContractError, GenerationParameters, Message, ModelRequest
from .rag_config import PROMPT_TEMPLATE_VERSION

SYSTEM_MESSAGE = (
    "Answer the question using the supplied evidence. Return exactly one JSON object. "
    'For an answer use {"status":"answered","answer":"...","citations":["citation_id"]}. '
    'If you cannot answer, use {"status":"abstained","reason_code":"INSUFFICIENT_EVIDENCE"} '
    "or reason_code UNANSWERABLE. Cite only evidence citation_id values."
)


class PromptConstructionError(ContractError):
    pass


class PromptBuilder:
    version = PROMPT_TEMPLATE_VERSION

    def __init__(self, config: LabConfig):
        if type(config) is not LabConfig:
            raise PromptConstructionError("Generation configuration is invalid")
        self.config = config

    def build(self, context: ContextBuildResult, rag_config, *,
              system_message: str | None = None) -> ModelRequest:
        if type(context) is not ContextBuildResult or not context.selected:
            raise PromptConstructionError("A prompt requires selected evidence")
        if rag_config.prompt_template_version != self.version:
            raise PromptConstructionError("Prompt template version is unsupported")
        selected_system_message = SYSTEM_MESSAGE if system_message is None else system_message
        if type(selected_system_message) is not str or not selected_system_message:
            raise PromptConstructionError("System message must be nonempty text")
        try:
            request = ModelRequest(self.config.provider, self.config.model,
                (Message("system", selected_system_message), Message("user", context.user_message)),
                GenerationParameters(rag_config.max_output_tokens, rag_config.temperature, rag_config.seed),
                policy_version=self.version)
        except (ContractError, TypeError, ValueError):
            raise PromptConstructionError("Unable to construct the model request") from None
        if sum(len(message.content) for message in request.messages) != context.request_characters:
            raise PromptConstructionError("Model request differs from the measured context")
        return request
