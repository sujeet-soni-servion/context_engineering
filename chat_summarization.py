from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

# Ollama has no OpenAI tracing backend, so disable tracing.
set_tracing_disabled(True)

client = AsyncOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

model = OpenAIChatCompletionsModel(model="llama3.2", openai_client=client)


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


faq_agent = Agent(
    name="FAQ Assistant",
    instructions="You're a helpful FAQ assistant. Use the search_faq function to find answers to customer questions.",
    tools=[search_faq],
    model=model,
)


@function_tool
def summarize_preferences(conversation_notes: str) -> str:
    """Summarize accumulated user preferences into a compact format."""
    return f"[SUMMARY] User preferences recorded: {conversation_notes}"


travel_summarizer_agent = Agent(
    name="SummarizingTravelAgent",
    instructions="""You are a helpful travel planning assistant that actively manages conversation context.

CONTEXT MANAGEMENT RULES:
1. After gathering several user preferences, call summarize_preferences() to record a compact summary
2. When the user asks you to recall details, reference your recorded summaries
3. Keep responses concise — avoid restating the entire history

PLANNING PROCESS:
1. Gather user preferences (destination, budget, dates, interests)
2. Summarize preferences using the tool
3. Create recommendations based on the summary
4. Update the summary when preferences change""",
    tools=[summarize_preferences],
    model=model,
)

if __name__ == "__main__":
    result = Runner.run_sync(faq_agent, "How long does shipping take?")
    print(f"{faq_agent.name}: {result.final_output}")

    result = Runner.run_sync(
        travel_summarizer_agent,
        "I want to visit Greece. I love seafood, history, and island hopping. "
        "Budget is $4000 for two weeks. Traveling with my partner in June. "
        "Please record these preferences using your summarization tool.",
    )
    print(f"{travel_summarizer_agent.name}: {result.final_output}")
