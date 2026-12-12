"""Model configuration and chat completions."""

import os

from openai import OpenAI


NEWAPI_GENERATOR = "gemini-4-neon"
NEWAPI_REVIEWER = "claude-opus-5-5"
NEWAPI_KEY_ENV = {NEWAPI_GENERATOR: "NEWAPI_KEY", NEWAPI_REVIEWER: "OPUS_KEY"}


class Models:
    def __init__(self, profile=None):
        self.profile = profile
        if profile == "newapi":
            base_url = os.getenv("NEWAPI_BASE_URL")
            if not base_url:
                raise ValueError("使用 --profile newapi 时请设置 NEWAPI_BASE_URL")
            self.generator = NEWAPI_GENERATOR
            self.reviewer = self.reflector = NEWAPI_REVIEWER
            self.clients = {}
            for model, variable in NEWAPI_KEY_ENV.items():
                key = os.getenv(variable)
                if not key:
                    raise ValueError(f"NewAPI 的 {model} 需要环境变量 {variable}")
                self.clients[model] = OpenAI(
                    base_url=base_url, api_key=key, timeout=90, max_retries=2
                )
        else:
            self.generator = os.getenv("AUTO_IDEA_MODEL")
            if not self.generator:
                raise ValueError("请设置 AUTO_IDEA_MODEL，或选择 --profile newapi，详见 README.md")
            self.reviewer = os.getenv("AUTO_IDEA_JUDGE_MODEL") or self.generator
            self.reflector = os.getenv("AUTO_IDEA_REFLECTION_MODEL") or self.generator
            self.client = OpenAI(timeout=90, max_retries=2)

    def complete(self, model, messages):
        options = {"model": model, "messages": messages}
        if self.profile == "newapi":
            client = self.clients[model]
            options["reasoning_effort"] = "xhigh"
        else:
            client = self.client
        result = client.chat.completions.create(**options)
        if not result.choices or not (result.choices[0].message.content or "").strip():
            raise ValueError(f"模型 {model} 返回了空文本")
        if result.choices[0].finish_reason == "length":
            raise ValueError(f"模型 {model} 的回复被截断，请缩短输入或调整服务输出上限")
        return result.choices[0].message.content.strip()

    def reflect(self, prompt):
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        return self.complete(self.reflector, prompt)
