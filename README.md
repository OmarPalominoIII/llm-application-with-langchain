# Práctica RA2 — Patrones, Miniapps y Asistente Multipatrones de Clínica Dental

Repositorio correspondiente a la práctica `ra2`, organizado en módulos de patrones, miniaplicaciones, *notebooks* de práctica y la aplicación multipatrón para una clínica dental con interfaz de consola y Streamlit.

---

## Características principales

* **Enrutamiento de consultas (`urgencia_dolor`, `reserva_cita`, `global`):** clasifica cada mensaje considerando el contexto reciente para atender urgencias dentales, gestionar reservas o resolver dudas generales de la clínica.
* **Encadenado secuencial (`Prompt Chaining`):** en `reserva_cita`, cuando se dispone de datos útiles de la reserva, encadena tres pasos consecutivos (`ficha` → `confirmación` → `SMS`) donde la salida de cada etapa alimenta a la siguiente.
* **Memoria conversacional (`SessionMemory`):** mantiene un historial acotado de los últimos turnos para dar continuidad al diálogo.
* **Seguimiento global de tokens (`TokenTraker`):** registra y acumula a lo largo de la sesión `llm_calls`, `input_tokens`, `output_tokens`, `reasoning_tokens` y `total_tokens`.
* **Doble interfaz para la app multipatrón:** incluye una consola interactiva (`console_app.py`) para validación rápida y una aplicación web en un único archivo (`streamlit_app.py`) con estado persistente en `st.session_state`.
* **Gestión de dependencias reproducible:** emplea `pyproject.toml` y `uv.lock` para mantener el entorno controlado.

---

## Estructura y descripción de archivos del proyecto

```text
ra2/
├── app_multippatern/
│   ├── console_app.py
│   ├── memory.py
│   ├── streamlit_app.py
│   └── workflow.py
├── mini_apps/
│   ├── app_chaining.py
│   └── app_routing.py
├── notebooks/
│   ├── 1.1_foundational_models.ipynb
│   ├── 1.2_chatbot.ipynb
│   ├── 1.3_practice_workflows_patterns.ipynb
│   └── 1.4_mini_apps.ipynb
├── patterns/
│   ├── task3_chatbot.py
│   ├── task4.py
│   └── token_tracker.py
├── pyproject.toml
└── uv.lock
