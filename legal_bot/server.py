"""Process entry point: validate configuration, build the answer pipeline and
serve HTTP. Uvicorn stops accepting connections on SIGINT/SIGTERM and waits
for in-flight answers to finish."""

from __future__ import annotations

import uvicorn

from legal_bot.app import build_app, configure_logging
from legal_bot.config import load_config
from legal_bot.service_factory import create_rag_service


def main() -> None:
    config = load_config()
    configure_logging(config.http.log_level)
    app = build_app(config, create_rag_service(config), web_root='web')
    uvicorn.run(
        app,
        host=config.http.host,
        port=config.http.port,
        access_log=False,
        log_level='warning',
        proxy_headers=config.http.trust_proxy,
        timeout_graceful_shutdown=config.rag.answer_timeout_ms // 1000 + 5,
    )


if __name__ == '__main__':
    main()
