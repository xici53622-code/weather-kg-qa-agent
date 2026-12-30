"""可插拔 LLM 客户端：配置 API Key 时走 OpenAI 兼容接口，否则离线证据抽取。"""
import requests

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT


class LLMClient:
    def __init__(self, api_key=LLM_API_KEY, base_url=LLM_BASE_URL, model=LLM_MODEL):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.available = bool(api_key)

    def chat(self, messages, temperature=0.2, max_tokens=600):
        if not self.available:
            return None
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=LLM_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
