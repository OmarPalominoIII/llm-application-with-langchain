from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from patterns.task3_chatbot import extract
from patterns.token_tracker import TokenTraker, UsageCallbackHandler

to_text = RunnableLambda(extract)

def run_dental_chaining(llm: Any, raw_request: str) -> dict[str, Any]:
    tracker = TokenTraker()
    callbacks = [UsageCallbackHandler(tracker)]

    step1_prompt = ChatPromptTemplate.from_template(
        """Extrae la información clave de esta solicitud de cita dental en una ficha breve (en español):
        - Paciente / tono de trato
        - Motivo o tratamiento solicitado
        - Disponibilidad mencionada
        - Alergias, miedos o notas relevantes (si no se mencionan, indica "No especificado")
    
        Solicitud:
        {raw_request}"""
    )

    ficha = (step1_prompt | llm | to_text).invoke(
        {"raw_request": raw_request},
        config={"callbacks": callbacks},
    )
    print(f"\n--- Paso 1: Ficha de recepción ---\n{ficha}")

    step2_prompt = ChatPromptTemplate.from_template(
        """A partir de esta ficha de recepción de una clínica dental, redacta un mensaje de confirmación de cita cordial y claro para el paciente (en español).
        Incluye: confirmación del motivo, recordatorio de llegar 10 minutos antes y traer pruebas o informes previos si los tuviera, y una nota para avisar si necesita cambiar la hora.
    
        Ficha:
        {ficha}"""
    )
    confirmacion = (step2_prompt | llm | to_text).invoke(
        {"ficha": ficha},
        config={"callbacks": callbacks},
    )
    print(f"\n--- Paso 2: Mensaje de confirmacion ---\n{confirmacion}")

    step3_prompt = ChatPromptTemplate.from_template(
        """Resume la siguiente confirmación de cita dental en un SMS en español de máximo 160 caracteres, claro y directo, sin emojis excesivos ni rodeos:

        {confirmacion}"""
    )

    sms = (step3_prompt | llm | to_text).invoke(
        {"confirmacion": confirmacion},
        config={"callbacks": callbacks},
    )
    print(f"\n--- Paso 3: Recordatorio SMS ({len(sms)} chars)---\n{sms}")
    tracker.print_summary("Tokens - Clinica dental (Prompt Chaining)")
    return {
        "ficha": ficha,
        "confirmacion": confirmacion,
        "sms": sms,
        "tokens": tracker.summary_dict(),
    }




