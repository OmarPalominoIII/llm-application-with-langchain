from typing import Any
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from app_multippatern.memory import SessionMemory
from app_multippatern.workflow import handle_turn
from patterns.token_tracker import TokenTraker

def print_session_tokens(tracker: TokenTraker, title: str = "Consumo acumulado de la sesión")-> None:
    print(f"\n--- {title} ---")
    print(f"Llamadas al modelo : {tracker.llm_calls}")
    print(f"Input tokens       : {tracker.input_tokens}")
    print(f"Output tokens      : {tracker.output_tokens}")
    print(f"Reasoning tokens   : {tracker.reasoning_tokens}")
    print(f"Total tokens       : {tracker.total_tokens}")

def run_console_session(llm: Any) -> None:
    memory = SessionMemory(max_turns=10)
    tracker = TokenTraker()

    print("=== Asistente de Clínica Dental (Consola) ===")
    print("Comandos disponibles: '/reset' para limpiar memoria, '/salir' para terminar.\n")

    while True:
        try:
            user_input = input("Paciente: ").strip()
        except(KeyboardInterrupt, EOFError):
            print("\nSesion finalizada")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/salir", "/exit", "salir"}:
            print("Cerrando sesión de Clinica Dental...")
            break
        if user_input.lower() in {"/reset", "/clear"}:
            memory.clear()
            print("[Memoria] Historial de conversación reinicado\n")
            continue
        result = handle_turn(
            llm=llm,
            user_message=user_input,
            memory=memory,
            tracker=tracker,
        )

        print(f"\n[Routing -> {result['category']}] Motivo: {result['reason']}")
        print(f"\nClinica:\n{result['reply']}")

        chain_data = result.get('chain')
        if chain_data:
            print("\n--- Prompt Chaining Activado ---")
            print(f"[1. Ficha] \n{chain_data['ficha']}")
            print(f"[2. Confirmacion] \n{chain_data['confirmacion']}")
            print(f"[3. SMS \n({len(chain_data['sms'])} chars)] \n{chain_data['sms']}")
        print_session_tokens(tracker)
        print()
    print_session_tokens(tracker, title="Resumen final de la sesión")

def main() -> None:
    load_dotenv()
    llm = init_chat_model(model="gpt-6-luna", use_responses_api=True)
    run_console_session(llm)
if __name__=="__main__":
    main()

