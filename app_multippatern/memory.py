from dataclasses import dataclass, field


@dataclass()
class ChatTurn:
    role: str
    content: str

@dataclass()
class SessionMemory:
    history: list[ChatTurn] = field(default_factory=list)
    max_turns: int = 10

    def add_user_message(self, text: str) -> None:
        self.history.append(ChatTurn(role="paciente", content=text.strip()))
        self._trim()
    def add_assistent_message(self, text: str) -> None:
        self.history.append(ChatTurn(role="clinica", content=text.strip()))
        self._trim()
    def _trim(self) -> None:
        max_message = self.max_turns * 2
        if len(self.history) > max_message:
            self.history = self.history[-max_message:]
    def format_history(self, last_n: int = 6) -> str:
        if not self.history:
            return "Sin historial previo en esta sesión."
        recent = self.history[-last_n:]
        return "\n".join(f"{turn.role.capitalize()}: {turn.content}" for turn in recent)
    def clear(self) -> None:
        self.history.clear()

