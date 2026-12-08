from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

# Ollama has no OpenAI tracing backend, so disable tracing.
set_tracing_disabled(True)

agent_configuration = {
    "default": {
        "provider": "Ollama",
        "model": "llama3.2",
        "api_key": "ollama",
        "base_url": "http://localhost:11434/v1",
    }
}

SELECTED_PROVIDER = "default"
config = agent_configuration.get(SELECTED_PROVIDER)

client = AsyncOpenAI(
    base_url=config.get("base_url"),
    api_key=config.get("api_key"),
)

model = OpenAIChatCompletionsModel(
    model=config.get("model"),
    openai_client=client,
)


# Tool definition: the SDK builds the JSON schema from the signature + docstring.
@function_tool
def search_faq(query: str) -> str:
    """Search the FAQ database for answers"""
    faqs = {
        "shipping": "Standard shipping takes 3-5 business days",
        "refund": "Refunds processed within 5-7 business days",
        "return": "Returns accepted within 30 days",
    }

    for topic, answer in faqs.items():
        if topic in query.lower():
            return answer
    return "No FAQ found for that topic"


# Agent = LLM + tools => specific task
faq_agent = Agent(
    name="FAQ Assistant",
    instructions="You're a helpful FAQ assistant. Use the search_faq function to find answers to customer questions.",
    tools=[search_faq],
    model=model,
    model_settings=ModelSettings(temperature=1.0),
)

if __name__ == "__main__":
    result = Runner.run_sync(faq_agent, "How long does shipping take?")
    print(f"{faq_agent.name}: {result.final_output}")
