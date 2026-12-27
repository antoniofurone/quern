# Plain single-turn chat against `quern serve` via Google ADK, using ADK's
# LiteLlm model wrapper pointed at quern's OpenAI-compatible endpoint
# instead of a real LLM provider.
#
#   quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100
#   GOOGLE_API_KEY=unused python google_adk_chat.py
#
# GOOGLE_API_KEY is required by ADK's own startup checks even though
# LiteLlm never uses it here -- any non-empty value works.

import asyncio

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

APP_NAME = "quern-adk-sample"
USER_ID = "local-user"


async def main():
    model = LiteLlm(
        model="openai/Llama-3.2-1B-Instruct",  # the "openai/" prefix tells litellm to use the OpenAI-compatible path
        api_base="http://127.0.0.1:8100/v1",
        api_key="not-needed",
        temperature=0.1,
        max_tokens=60,
        seed=2,
    )
    agent = LlmAgent(name="quern_test_agent", model=model, instruction="You are terse.")
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)

    message = types.Content(role="user", parts=[types.Part(text="Replace the email in this sentence with [EMAIL]: Contact Jane Doe at jane.doe@example.com for details.")])
    async for event in runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(part.text)


asyncio.run(main())
