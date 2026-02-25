import types
import unittest
from unittest.mock import patch

from fastapi.responses import ORJSONResponse

from sglang.srt.entrypoints import http_server


class _FakeTokenizerManager:
    def generate_request(self, _obj, _request):
        async def _gen():
            yield {
                "text": "ok",
                "meta_info": {
                    "top_logprobs": [[float("-inf"), -1, None]],
                },
            }

        return _gen()


class TestGenerateRequestOrjsonResponse(unittest.IsolatedAsyncioTestCase):
    async def test_non_stream_generate_uses_orjson_response(self):
        fake_state = types.SimpleNamespace(tokenizer_manager=_FakeTokenizerManager())
        fake_obj = types.SimpleNamespace(stream=False)

        with patch.object(http_server, "_global_state", fake_state):
            resp = await http_server.generate_request(fake_obj, request=None)

        self.assertIsInstance(resp, ORJSONResponse)
        self.assertIn(b"null", resp.body)
        self.assertNotIn(b"-Infinity", resp.body)
