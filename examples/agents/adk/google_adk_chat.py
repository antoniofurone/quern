# Plain single-turn chat against `quern serve` via Google ADK. Uses the
# quern_agent package's root_agent (same config `adk web` lists, see
# quern_agent/agent.py -- including its QUERN_BASE_URL/QUERN_MODEL env
# handling) but runs it non-interactively via InMemoryRunner, as the ADK
# counterpart to lc/langchain_chat.py for issue #128's automated
# local-vs-remote qualification.
#
#   quern serve --model-dir models/Llama-3.2-1B-Instruct --port 8100
#   GOOGLE_API_KEY=unused python google_adk_chat.py
#
# GOOGLE_API_KEY is required by ADK's own startup checks even though
# LiteLlm never uses it here -- any non-empty value works.

import asyncio

from google.adk.runners import InMemoryRunner
from google.genai import types

from quern_agent.agent import root_agent

APP_NAME = "quern-adk-sample"
USER_ID = "local-user"


async def main():
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)

    message = types.Content(role="user", parts=[types.Part(text="Replace the email in this sentence with [EMAIL]: Contact Jane Doe at jane.doe@example.com for details.")])
    async for event in runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(part.text)


asyncio.run(main())
