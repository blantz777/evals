# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""One model call: Ollama /api/chat, as git-agent's coder makes it (the role's num_ctx, think and
num_predict), through the router's node gate at background priority. Sampled as production samples
(git-agent sets no temperature or seed, so the model's own defaults apply; evals#1), or, with
fixed=True, at temperature 0 and a fixed seed (the judge, and runs before evals#1)."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass

from .config import Role

SEED = 42
_THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass(frozen=True)
class Reply:
    """What the model answered, without its reasoning, and what it cost."""

    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


def chat(
    role: Role, prompt: str, timeout: float = 1800, model: str | None = None, fixed: bool = False
) -> Reply:
    """Asks the role's model (or another, for a candidate run) one question."""
    options: dict = {"num_ctx": role.num_ctx, "num_predict": role.num_predict}
    if fixed:
        options |= {"temperature": 0, "seed": SEED}
    body = {
        "model": model or role.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": role.think,
        "options": options,
    }
    request = urllib.request.Request(
        role.url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "X-Cluster-Priority": "background"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    text = _THINK.sub("", data.get("message", {}).get("content", "")).strip()
    return Reply(
        text=text,
        prompt_tokens=int(data.get("prompt_eval_count", 0)),
        output_tokens=int(data.get("eval_count", 0)),
        seconds=round(time.monotonic() - start, 1),
    )
