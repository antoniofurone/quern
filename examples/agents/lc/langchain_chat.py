# Plain single-turn chat against `quern serve` via LangChain's own OpenAI
# client -- no quern-specific code needed, just a `base_url` override.
#
#   quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100
#   python langchain_chat.py
#
# QUERN_BASE_URL / QUERN_MODEL come from examples/agents/.env (copy
# .env.example there) or real env vars, so this same script runs
# against a local quern serve or an SSH-tunneled remote pod without
# editing it -- see cloud/runpod/run_agent_qualification.sh (issue #128).

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

llm = ChatOpenAI(
    base_url=os.environ.get("QUERN_BASE_URL", "http://127.0.0.1:8100/v1"),
    api_key="not-needed",  # quern doesn't check one; the client still requires a non-empty string
    model=os.environ.get("QUERN_MODEL", "Llama-3.2-1B-Instruct"),  # informational only -- one model per quern process, set by --model-dir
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
