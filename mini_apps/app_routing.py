import enum
from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel
from patterns.task3_chatbot import extract
from patterns.token_tracker import TokenTraker, UsageCallbackHandler

to_text = RunnableLambda(extract)

class PatientIntent(str, enum.Enum):
    URGENCIA_DOLOR = "urgencia_dolor"
    RESERVA_CITA = "reserva_cita"
    PRESUPUESTO_TRATAMIENTO = "presupuesto_tratamiento"

class TriageDecision(BaseModel):
    intent: PatientIntent
    reasoning: str

def run_dental_routing(llm: Any, patient_message: str) -> dict[str, Any]:
    tracker = TokenTraker()
    callbacks = [UsageCallbackHandler(tracker)]
    router_prompt = ChatPromptTemplate.from_template(
        """Clasifica el mensaje del paciente de una clínica dental en una de estas categorías:
        - urgencia_dolor: Dolor agudo, inflamación, flemón, sangrado o diente roto/golpeado.
        - reserva_cita: Solicitud para pedir, cambiar o consultar disponibilidad de una cita.
        - presupuesto_tratamiento: Preguntas sobre precios, financiación o costes de tratamientos (ortodoncia, implantes, carillas, etc.).
    
        Mensaje del paciente:
        {message}"""
    )

    structured_router = router_prompt | llm.with_structured_output(TriageDecision)
    decision: TriageDecision = structured_router.invoke(
        {"message": patient_message},
        config={"callbacks": callbacks},
    )
    print(f"[Routing] Intención: {decision.intent.value} | Motivo: {decision.reasoning}")

    if decision.intent == PatientIntent.URGENCIA_DOLOR:
        branch_prompt = ChatPromptTemplate.from_template(
            """Eres recepcionista y triaje de una clínica dental. El paciente reporta una urgencia.
            Responde en español con empatía y claridad:
            1. Valida la urgencia e indícale que se priorizará un hueco de urgencia hoy mismo.
            2. Da recomendaciones generales de alivio temporal seguras (sin recetar fármacos concretos) y qué señales de alarma requieren atención inmediata.
            3. Pide teléfono de contacto y si tiene fiebre o inflamación facial.
    
            Mensaje del paciente: {message}"""
        )
    elif decision.intent == PatientIntent.RESERVA_CITA:
        branch_prompt = ChatPromptTemplate.from_template(
            """Eres asistente de citas de una clínica dental. Responde en español de forma amable y práctica:
            1. Resume el motivo o tratamiento que parece necesitar el paciente.
            2. Pide los datos mínimos para agendar: nombre completo, días/turnos preferidos (mañana o tarde) y si es primera visita.
            3. Mantén el mensaje breve y fácil de responder.
    
            Mensaje del paciente: {message}"""
        )
    else:
        branch_prompt = ChatPromptTemplate.from_template(
            """Eres asesor de atención al paciente de una clínica dental. Responde en español con transparencia:
            1. Explica que el presupuesto exacto depende de una valoración clínica previa (radiografía/exploración).
            2. Indica qué suele cubrir la primera visita diagnóstica y las opciones de financiación habituales en clínica.
            3. Invita al paciente a reservar una primera consulta de valoración.
    
            Mensaje del paciente: {message}"""
        )

    response_text = (branch_prompt | llm | to_text).invoke(
        {"message": patient_message},
        config={"callbacks": callbacks},
    )
    print(f"\nRespuesta al paciente\n{response_text}")
    tracker.print_summary("Tokens - Clinica dental (Routing)")
    return {
        "intent": decision.intent.value,
        "reasoning": decision.reasoning,
        "response": response_text,
        "tokens": tracker.summary_dict(),
    }
