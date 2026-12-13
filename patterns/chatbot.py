from langchain_core.messages import HumanMessage, SystemMessage

def extract(response) -> str:
    content = response.content if hasattr(response, "content") else response
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(content)

chat_history = [
    SystemMessage(content="Eres un asistente útil y conciso")
]
def run_console_chatbot(llm, history):
    print("Chatbot listo! (escribe 'salir' para terminar)\n")
    while True:
        user_input = input("Tú; ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("salir","exit","quit"):
            print("Fin del chat")
            break
        history.append(HumanMessage(content=user_input))
        ai_msg = llm.invoke(history)
        history.append(ai_msg)
        print(f"Bot: {extract(ai_msg)}\n")