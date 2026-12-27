# Plain single-turn chat against `quern serve` via LangChain's own OpenAI
# client -- no quern-specific code needed, just a `base_url` override.
#
#   quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100
#   python langchain_chat.py

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://127.0.0.1:8100/v1",
    api_key="not-needed",  # quern doesn't check one; the client still requires a non-empty string
    model="Llama-3.2-1B-Instruct",  # informational only -- one model per quern process, set by --model-dir
    temperature=0.1,
    max_tokens=60,
    seed=2,
)

resp = llm.invoke(
    [
        ("system", "You are terse."),
        ("user", "Replace the email in this sentence with [EMAIL]: Contact Jane Doe at jane.doe@example.com for details."),
    ]
)
print(resp.content)
