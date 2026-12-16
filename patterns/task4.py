import enum
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel
from .task3_chatbot import extract

to_text = RunnableLambda(extract)

class Category(str, enum.Enum):
    WEATHER = "weather"
    SCIENCE = "science"
    UNKNOWN = "unknown"

class RoutingDecision(BaseModel):
    category: Category
    reasoning: str

def build_prompting_chaining(llm):
    original_text = (
        "Large language models are powerful AI systems trained on vast amounts of text data. "
        "They can generate human-like text, translate languages, write different kinds of creative "
        "content, and answer your questions in an informative way."
    )

    summarize_prompt = ChatPromptTemplate.from_template(
        "Summarize the following text a in one sentence: {text}"
    )
    summary = (summarize_prompt | llm | to_text).invoke({"text": original_text})
    print(f"Summary: {summary}")

    translate_prompt = ChatPromptTemplate.from_template(
        "Translate the following summary into French, only return the translation, no other text: {summary}"
    )
    translation = (translate_prompt | llm | to_text).invoke({"summary": summary})
    print(f"Translation: {translation}")

    return {"summary": summary, "translation": translation}

def build_routing_worlflow(llm, user_query: str = "What's the weather like in Paris?"):
    router_prompt_text = f"""
        Analyze the user query below and determine its category.
        Categories:
        - weather: For questions about weather conditions.
        - science: For questions about science.
        - unknown: If the category is unclear.

        Query: {user_query}
    """

    structured_llm = llm.with_structured_output(RoutingDecision)
    decision: RoutingDecision = structured_llm.invoke(router_prompt_text)

    print(
        f"Routing Decision: Category={decision.category}, Reasoning={decision.reasoning}"
    )

    if decision.category == Category.WEATHER:
        weather_prompt = ChatPromptTemplate.from_template(
            "Provide a brief weather forecast for the location mentioned in: '{query}'"
        )
        final_response = (weather_prompt | llm | to_text).invoke({"query": user_query})
    elif decision.category == Category.SCIENCE:
        science_prompt = ChatPromptTemplate.from_template("{query}")
        final_response = (science_prompt | llm | to_text).invoke({"query": user_query})
    else:
        unknown_prompt = ChatPromptTemplate.from_template(
            "The user query is: {router_prompt}, but could not be answered. "
            "Here is the reasoning: {reasoning}. "
            "Write a helpful response to the user for him to try again.")
        final_response = (unknown_prompt | llm | to_text).invoke({
            "router_prompt": router_prompt_text,
            "reasoning": decision.reasoning,
        })
    print(f"\n Final response: {final_response}")
    return final_response

async def build_parallelization_workflow(llm):
    topic = "a friendly robot exploring a jungle"
    idea_prompt = ChatPromptTemplate.from_template(
        "Write a short, {tone} story idea about {topic}"
    )

    idea_chain = idea_prompt | llm | to_text
    inputs = [
        {"tone": "Adventures", "topic": topic},
        {"tone": "funny", "topic": topic},
        {"tone": "mysterious", "topic": topic},
    ]
    start_time = time.time()
    results = await idea_chain.abatch(inputs)
    end_time = time.time()

    print(f"Time taken: {end_time - start_time} seconds")
    print("\n--- Individual results ---")
    for i, result in enumerate(results):
        print(f"Result {i + 1}: {result}\n" )

    story_ideas = "\n".join([f"Idea {i + 1}: {result}" for i, result in enumerate(results)])
    aggregation_prompt = ChatPromptTemplate.from_template(
        "Combine the following three story ideas into a single, cohesive summary paragraph:\n{story_ideas}"
    )
    final_summary = (aggregation_prompt | llm | to_text).invoke({"story_ideas": story_ideas})
    print(f"\n--- Aggregated summary ---\n{final_summary}")
    return final_summary


