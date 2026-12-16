import enum

from pydantic import BaseModel
from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from app_multippatern.memory import SessionMemory
from patterns.token_tracker import TokenTraker, UsageCallbackHandler
from patterns.task3_chatbot import extract

to_text = RunnableLambda(extract)

class RoutingCategory(str, enum.Enum):
    URGENCIA_DOLOR = "urgencia_dolor"
    RESERVA_CITA = "reserva_cita"
    GLOBAL = "global"

class RouteClassification(BaseModel):
    category: RoutingCategory
    reason: str
    ready_for_chaining: bool = False

def run_chaining_pipeline(llm: Any, raw_request: str, callbacks: list[Any]) -> dict[str, str]:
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
    step3_prompt = ChatPromptTemplate.from_template(
        """Resume la siguiente confirmación de cita dental en un SMS en español de máximo 160 caracteres, claro y directo, sin rodeos:
        {confirmacion}"""
    )

    sms = (step3_prompt | llm | to_text).invoke(
        {"confirmacion": confirmacion},
        config={"callbacks": callbacks},
    )

    return {
        "ficha": ficha,
        "confirmacion": confirmacion,
        "sms": sms,
    }

def handle_turn(llm: Any, user_message: str, memory: SessionMemory, tracker: TokenTraker) -> dict[str, Any]:
    callbacks = [UsageCallbackHandler(tracker)]
    history_text = memory.format_history()

    router_prompt = ChatPromptTemplate.from_template(
        """Eres el clasificador de recepción de una clínica dental.
        Analiza el mensaje actual teniendo en cuenta el historial reciente y clasifícalo en:
        - urgencia_dolor: Dolor agudo, golpe, diente roto, inflamación, sangrado o urgencia dental.
        - reserva_cita: Pedir, cambiar, confirmar o consultar disponibilidad para una cita.
        - global: Consultas generales de la clínica (horarios, ubicación, servicios generales, preguntas amplias que no son urgencia ni cita concreta).
    
        Marca ready_for_chaining en True solo si el mensaje es de reserva_cita y ya incluye al menos un dato concreto de motivo o disponibilidad/nombre para preparar ficha, confirmación y SMS.
        Historial reciente:
        {history}
        Mensaje actual:
        {message}"""
    )

    classification: RouteClassification = (
        router_prompt | llm.with_structured_output(RouteClassification)
    ).invoke(
        {"history": history_text, "message": user_message},
        config={"callbacks": callbacks},
    )

    if classification.category == RoutingCategory.URGENCIA_DOLOR:
        branch_prompt = ChatPromptTemplate.from_template(
            """Eres recepcionista y triaje de una clínica dental. Responde en español con empatía y claridad:
            1. Prioriza la atención de urgencia.
            2. Da medidas básicas de alivio temporal seguras (sin recetar fármacos concretos) y señales de alarma para acudir de inmediato.
            3. Pide teléfono de contacto y si hay fiebre o inflamación.
            Historial reciente:
            {history}
            Mensaje del paciente:
            {message}"""
        )
    elif classification.category == RoutingCategory.RESERVA_CITA:
        branch_prompt = ChatPromptTemplate.from_template(
            """Eres asistente de citas de una clínica dental. Responde en español de forma cercana y práctica:
            1. Confirma qué tratamiento o gestión de cita se está tratando según el historial y el mensaje.
            2. Pide los datos mínimos que falten (nombre, día/franja preferida, si es primera visita o alergias/notas).
            Historial reciente:
            {history}
            Mensaje del paciente:
            {message}"""
        )
    else:
        branch_prompt = ChatPromptTemplate.from_template(
            """Eres el asistente general de una clínica dental. Responde en español de forma clara y útil a preguntas generales sobre la clínica, sus servicios, funcionamiento o indicaciones habituales, y ofrece ayuda si quiere pedir cita o tiene una urgencia.
            Historial reciente:
            {history}
            Mensaje del paciente:
            {message}"""
        )
    reply = (branch_prompt | llm | to_text).invoke(
        {"history": history_text, "message": user_message},
        config={"callbacks": callbacks},
    )

    chain_output: dict[str, str] | None = None
    if classification.category == RoutingCategory.RESERVA_CITA and classification.ready_for_chaining:
        enriched_request = f"Historial:\n{history_text}\n\nSolicitud actual:\n{user_message}"
        chain_output = run_chaining_pipeline(
            llm=llm,
            raw_request=enriched_request,
            callbacks=callbacks,
        )

    memory.add_user_message(user_message)
    memory.add_assistent_message(reply)

    return {
        "category": classification.category.value,
        "reason": classification.reason,
        "reply": reply,
        "chain": chain_output,
        "tokens": tracker.summary_dict(),
    }