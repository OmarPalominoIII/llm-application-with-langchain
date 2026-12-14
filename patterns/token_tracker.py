from dataclasses import dataclass
from langchain_core.callbacks import BaseCallbackHandler
from typing import Any

@dataclass
class TokenTraker:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0

    def add_usage(self, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        self.input_tokens += usage.get("input_tokens") or 0
        self.output_tokens += usage.get("output_tokens") or 0

        out_details = usage.get("output_token_details") or {}
        if isinstance(out_details, dict):
            self.reasoning_tokens += int(out_details.get("reasoning_tokens") or 0)

        if not out_details and usage.get("reasoning_tokens"):
            self.reasoning_tokens += int(usage.get("reasoning_tokens") or 0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.reasoning_tokens

    def summary_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            }
    def print_summary(self, title: str = "Resumen de tokens") -> None:
        print(f"\n--- {title} ---")
        print(f"Llamadas al modelo : {self.llm_calls}")
        print(f"Input tokens       : {self.input_tokens}")
        print(f"Output tokens      : {self.output_tokens}")
        print(f"Reasoning tokens   : {self.reasoning_tokens}")
        print(f"Total tokens       : {self.total_tokens}")

class UsageCallbackHandler(BaseCallbackHandler):
    def __init__(self, tracker: TokenTraker) -> None:
        super().__init__()
        self.tracker = tracker

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.tracker.llm_calls += 1

        for gen_list in getattr(response, "generations",[]) or []:
            for gen in gen_list or []:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None)
                if usage:
                    self.tracker.add_usage(usage)
                    return
        llm_output = getattr(response, "llm_output", None) or {}
        if isinstance(llm_output, dict):
            token_usage = llm_output.get("token_usage") or llm_output.get("usage")
            if isinstance(token_usage, dict):
                self.tracker.add_usage(token_usage)