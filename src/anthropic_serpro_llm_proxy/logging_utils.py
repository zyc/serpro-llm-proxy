from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass


@dataclass
class Logger:
    debug_enabled: bool
    json_output: bool

    def log(self, level: str, message: str, **fields):
        if not self.debug_enabled and level == "debug":
            return
        if self.json_output:
            payload = {"ts": round(time.time(), 3), "level": level, "msg": message, **fields}
            print(json.dumps(payload, ensure_ascii=False), file=sys.stderr, flush=True)
            return
        extra = " ".join(f"{k}={v!r}" for k, v in fields.items())
        print(f"[{level}] {message} {extra}".rstrip(), file=sys.stderr, flush=True)
