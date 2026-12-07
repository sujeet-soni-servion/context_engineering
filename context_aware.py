from openai import OpenAI
import json
from typing import List

agent_configuration={
    "default":{
        "provider": "Ollama",
        "model": "llama3.2",
        "api_key": "ollama",
        "base_url": "http://localhost:11434/v1"
    }
}

SELECTED_PROVIDER = "default"
config = agent_configuration.get(SELECTED_PROVIDER)

client = OpenAI(
    base_url = config.get("base_url"),
    api_key = config.get("api_key")
)

# Agent - LLM + tool => specific task

class SupportAgent:
    def __init__(self, name: str, role: str, tools: List[callable]):
        self.name = name
        self.role = role
        self.tools = {tool.__name__: tool for tool in tools}

    def respond(self, message:str) -> str:

        tool_descriptions = []
        for name, func in self.tools.items():
            tool_descriptions.append({
                "type": "function",
                "function": {
                    "name": name,
                    "descriptions": func.__doc__ or f"Function {name}",
                    "parameters":{
                        "type": "object",
                        "properties": {
                            "query": { "type": "string", "description": "The input query"}
                        },
                        "required": ["query"]
                    }
                }
            })

        response = client.chat.completions.create(
            model= config.get("model"),
            messages=[{ "role": "system", "content": self.role },
                      { "role": "user", "content": message}],
            temperature=1.0,
            tools=tool_descriptions,
            tool_choice="auto"
        )

        if response.choices[0].message.tool_calls:
            tool_call = response.choices[0].message.tool_calls[0]
            func_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            if func_name in self.tools:
                result = self.tools[func_name](arguments["query"])
                return f"{self.name}: {result}"
        return f"{self.name}: {response.choices[0].message.content}"


# tool definition
# Test it out
def search_faq(query: str) -> str:
    """Search the FAQ database for answers"""
    faqs = {
        "shipping": "Standard shipping takes 3-5 business days",
        "refund": "Refunds processed within 5-7 business days",
        "return": "Returns accepted within 30 days"
    }

    for topic, answer in faqs.items():
        if topic in query.lower():
            return answer
    return "No FAQ found for that topic"

# create Agent
faq_agent = SupportAgent(
    name="FAQ Assistant",
    role="You're a helpful FAQ assistant. Use the search_faq function to find answers to customer questions.",
    tools=[search_faq]
)

print(faq_agent.respond("How long does shipping take?"))