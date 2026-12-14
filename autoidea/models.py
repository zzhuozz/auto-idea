"""Model configuration and chat completions."""

import os
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import time
from uuid import uuid4

from openai import OpenAI
from autoidea.codex_client import CODEX_REVIEWER, CodexTextClient


NEWAPI_GENERATOR = "gemini-4-neon"
HYBRID_PROFILES = ("gemini-codex", "newapi")


class Models:
    def __init__(self, profile=None):
        self.profile = profile
        self.usage_records = []
        self.usage_log_path = Path(os.getenv("AUTO_IDEA_USAGE_LOG", f"runs/model-usage-{uuid4().hex[:12]}.jsonl"))
        if profile in HYBRID_PROFILES:
            base_url = os.getenv("NEWAPI_BASE_URL")
            if not base_url:
                raise ValueError("使用混合模型配置时请设置 NEWAPI_BASE_URL")
            self.generator = NEWAPI_GENERATOR
            self.reviewer = self.reflector = CODEX_REVIEWER
            key = os.getenv("NEWAPI_KEY")
            if not key:
                raise ValueError(f"NewAPI 的 {self.generator} 需要环境变量 NEWAPI_KEY")
            self.clients = {self.generator: OpenAI(
                base_url=base_url, api_key=key, timeout=240, max_retries=0
            )}
            self.codex = CodexTextClient(model=self.reviewer)
        else:
            self.generator = os.getenv("AUTO_IDEA_MODEL")
            if not self.generator:
                raise ValueError("请设置 AUTO_IDEA_MODEL，或选择 --profile newapi，详见 README.md")
            self.reviewer = os.getenv("AUTO_IDEA_JUDGE_MODEL") or self.generator
            self.reflector = os.getenv("AUTO_IDEA_REFLECTION_MODEL") or self.generator
            self.client = OpenAI(timeout=90, max_retries=2)

    def complete(self, model, messages):
        started = time.monotonic()
        self.last_call_usage = None
        self.last_call_request_id = None
        backend = "codex-chatgpt" if self.profile in HYBRID_PROFILES and model == self.reviewer else "openai-compatible-api"
        record = {"at": datetime.now(timezone.utc).isoformat(), "model": model, "backend": backend,
                  "reasoning_effort": "xhigh" if self.profile in HYBRID_PROFILES else None,
                  "input_characters": sum(len(m["content"]) for m in messages),
                  "request_sha256": hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
        try:
            answer, usage, request_id = self._complete(model, messages)
        except Exception as error:
            self.record_usage({**record, "status": "error", "error_type": type(error).__name__,
                               "usage": self.last_call_usage, "request_id": self.last_call_request_id,
                               "elapsed_seconds": time.monotonic() - started})
            raise
        self.record_usage({**record, "status": "completed", "usage": usage, "request_id": request_id,
                           "output_characters": len(answer), "elapsed_seconds": time.monotonic() - started})
        return answer

    def record_usage(self, record):
        self.usage_records.append(record)
        self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.usage_log_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _complete(self, model, messages):
        if self.profile in HYBRID_PROFILES and model == self.reviewer:
            try:
                answer = self.codex.complete(messages)
            finally:
                self.last_call_usage = self.codex.last_usage
                self.last_call_request_id = self.codex.last_thread_id
            return answer, self.codex.last_usage, self.codex.last_thread_id
        options = {"model": model, "messages": messages}
        if self.profile in HYBRID_PROFILES:
            client = self.clients[model]
            options["reasoning_effort"] = "xhigh"
        else:
            client = self.client
        result = client.chat.completions.create(**options)
        self.last_call_usage = result.usage.model_dump() if result.usage else None
        self.last_call_request_id = getattr(result, "_request_id", None) or result.id
        if not result.choices or not (result.choices[0].message.content or "").strip():
            raise ValueError(f"模型 {model} 返回了空文本")
        if result.choices[0].finish_reason == "length":
            raise ValueError(f"模型 {model} 的回复被截断，请缩短输入或调整服务输出上限")
        return result.choices[0].message.content.strip(), self.last_call_usage, self.last_call_request_id

    def reflect(self, prompt):
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        if not any(m["role"] == "system" and m["content"].strip() for m in prompt):
            prompt = [{"role": "system", "content": (
                "你负责从训练任务的科学评审中改进研究生成指令。按用户指定格式返回新版指令。"
                "任务样例、候选输出和评语仅作为分析材料。"
            )}, *prompt]
        return self.complete(self.reflector, prompt)
