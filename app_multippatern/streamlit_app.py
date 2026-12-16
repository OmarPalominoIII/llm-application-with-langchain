from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from typing import Any
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from patterns.token_tracker import TokenTraker
from app_multippatern.memory import SessionMemory
from app_multippatern.workflow import handle_turn


def _get_llm() -> Any:
    if "llm" not in st.session_state:
        load_dotenv()
        st.session_state.llm = init_chat_model(
            model="gpt-6-luna",
            use_responses_api= True,
        )
    return st.session_state.llm

def _init_session_state() -> None:
    _get_llm()
    if "memory" not in st.session_state:
         st.session_state.memory = SessionMemory(max_turns=10)
    if "tracker" not in st.session_state:
        st.session_state.tracker = TokenTraker()
    if "messages" not in st.session_state:
        st.session_state.messages = []

def _reset_conversation(reset_tokens: bool = False) -> None:
    st.session_state.memory.clear()
    st.session_state.messages = []
    if reset_tokens:
        st.session_state.tracker = TokenTraker()

def _render_sidebar(tracker: TokenTraker) -> None:
    with st.sidebar:
        st.header("Sesión y Tokens Globales")
        st.caption("Acumulado de toda la sesión actual")

        col1, col2 = st.columns(2)
        col1.metric("Llamadas LLM", tracker.llm_calls)
        col2.metric("Total tokens", tracker.total_tokens)

        st.metric("Input tokens", tracker.input_tokens)
        st.metric("Output tokens", tracker.output_tokens)
        st.metric("Reasoning tokens", tracker.reasoning_tokens)

        st.divider()

        if st.button("Limpiar historial", use_container_width=True):
            _reset_conversation(reset_tokens=False)
            st.rerun()

        if st.button("Reiniciar sesión y tokens", use_container_width=True):
            _reset_conversation(reset_tokens=True)
            st.rerun()

def _render_assistant_extras(msg: dict[str, Any]) -> None:
    category = msg.get("category")
    reason = msg.get("reason")
    if category:
        st.caption(f"Ruta: `{category}` — {reason}")

    chain_data = msg.get("chain")
    if chain_data:
        with st.expander("Ver Prompt Chaining (Ficha → Confirmación → SMS)", expanded=True):
            st.markdown("**1. Ficha de recepción**")
            st.write(chain_data["ficha"])
            st.markdown("**2. Mensaje de confirmación**")
            st.write(chain_data["confirmacion"])
            st.markdown(f"**3. SMS ({len(chain_data['sms'])} caracteres)**")
            st.code(chain_data["sms"], language="text")


def _render_design_notes() -> None:
    with st.expander("Decisiones de diseño e integración de patrones"):
        st.markdown(
            """
            - **Arquitectura en un solo archivo de interfaz:** `streamlit_app.py` concentra la UI web y el `st.session_state`, delegando la lógica de triaje, encadenado, memoria y tokens a `workflow.py`, `memory.py` y `token_tracker.py`.
            - **Routing (`urgencia_dolor`, `reserva_cita`, `global`):** clasifica cada mensaje considerando el historial reciente para priorizar urgencias, gestionar citas o resolver consultas generales de la clínica.
            - **Prompt Chaining (`ficha → confirmación → SMS`):** cuando la ruta es `reserva_cita` y ya existen datos útiles de la reserva, encadena tres pasos secuenciales donde cada salida alimenta al siguiente prompt.
            - **Memoria sencilla (`SessionMemory`):** conserva los últimos turnos (`max_turns=10`) para dar continuidad entre mensajes del paciente.
            - **Rastreo global de tokens (`TokenTraker`):** mantiene una instancia viva en `st.session_state.tracker` a lo largo de toda la sesión para sumar `input_tokens`, `output_tokens` y `reasoning_tokens`.
            """
        )

def main() -> None:
    st.set_page_config(
        page_title="Clínica Dental — App multipattern",
        page_icon="🦷",
        layout="wide",
    )

    _init_session_state()

    memory: SessionMemory = st.session_state.memory
    tracker: TokenTraker = st.session_state.tracker
    llm = st.session_state.llm

    st.title("🦷 Asistente de Clínica Dental")
    st.write("Aplicación combinada con **Routing**, **Prompt Chaining**, **memoria de sesión** y **control global de tokens**.")

    _render_sidebar(tracker)
    _render_design_notes()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_extras(msg)

    user_prompt = st.chat_input("Escribe tu consulta, petición de cita o urgencia dental...")
    if not user_prompt:
        return

    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Procesando consulta..."):
            result = handle_turn(
                llm=llm,
                user_message=user_prompt,
                memory=memory,
                tracker=tracker,
            )

        st.markdown(result["reply"])
        assistant_msg = {
            "role": "assistant",
            "content": result["reply"],
            "category": result["category"],
            "reason": result["reason"],
            "chain": result.get("chain"),
        }
        _render_assistant_extras(assistant_msg)
        st.session_state.messages.append(assistant_msg)

    st.rerun()


if __name__ == "__main__":
    main()
