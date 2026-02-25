#!/usr/bin/env python3
"""Command-line interface for the Anthropic SERPRO LLM proxy."""

from __future__ import annotations

import traceback

from .config import ProxyConfig, build_arg_parser, config_from_args, load_dotenv_if_present
from .logging_utils import Logger
from .server import run_server


def main():
    """Start the proxy CLI entrypoint."""
    load_dotenv_if_present()
    defaults = ProxyConfig.from_env()
    parser = build_arg_parser(defaults)
    args = parser.parse_args()
    cfg = config_from_args(args)
    logger = Logger(debug_enabled=cfg.debug, json_output=cfg.log_json)
    try:
        run_server(cfg, logger)
    except KeyboardInterrupt:
        print("\nproxy stopped", flush=True)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
