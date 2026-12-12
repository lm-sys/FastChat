import json
import unittest
from dataclasses import asdict
from unittest.mock import patch

from httpx import ASGITransport, AsyncClient

from fastchat.conversation import get_conv_template
from fastchat.serve import openai_api_server


async def fetch_worker_data(url, pload=None, name=None):
    responses = {
        "/list_models": ["test-model"],
        "/get_worker_address": "http://worker",
        "/model_details": 100,
        "/count_token": 1,
        "/worker_get_conv_template": asdict(get_conv_template("vicuna_v1.1")),
    }
    return responses["/" + url.rsplit("/", 1)[1]]


async def stream_worker_completion(payload, worker_addr):
    yield {"error_code": 0, "text": payload["prompt"]}
    yield {"error_code": 0, "text": payload["prompt"], "finish_reason": "stop"}


class CompletionStreamIndexTest(unittest.IsolatedAsyncioTestCase):
    @patch.object(openai_api_server, "fetch_remote", fetch_worker_data)
    @patch.object(
        openai_api_server, "generate_completion_stream", stream_worker_completion
    )
    async def test_multiple_prompts_have_distinct_choice_indices(self):
        async with AsyncClient(
            transport=ASGITransport(app=openai_api_server.app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/completions",
                json={
                    "model": "test-model",
                    "prompt": ["first", "second"],
                    "n": 2,
                    "stream": True,
                },
            )
        self.assertEqual(response.status_code, 200)
        events = [
            line[len("data: ") :]
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events.pop(), "[DONE]")
        choices = [json.loads(event)["choices"][0] for event in events]
        self.assertEqual(
            [(choice["index"], choice["text"]) for choice in choices if choice["text"]],
            [(0, "first"), (1, "first"), (2, "second"), (3, "second")],
        )
        self.assertEqual(
            [
                choice["index"]
                for choice in choices
                if choice["finish_reason"] == "stop"
            ],
            [0, 1, 2, 3],
        )
