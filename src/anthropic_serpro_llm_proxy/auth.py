"""Authentication utilities for upstream token handling."""

from __future__ import annotations

import base64
import json
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import ProxyConfig
from .logging_utils import Logger


class UpstreamAuthProvider:
    """Provides OAuth2 or static token authentication for upstream LLM service."""

    def __init__(self, cfg: ProxyConfig, logger: Logger):
        self._cfg = cfg
        self._logger = logger
        self._lock = threading.Lock()
        self._access_token = ""
        self._expires_at_epoch = 0.0

    @property
    def mode(self) -> str:
        """Return the active upstream auth mode."""
        if self._cfg.has_upstream_oauth():
            return "oauth2_client_credentials"
        if self._cfg.has_static_upstream_token():
            return "static_bearer"
        return "none"

    @property
    def can_refresh(self) -> bool:
        """Return whether the provider can refresh credentials automatically."""
        return self._cfg.has_upstream_oauth()

    def is_configured(self) -> bool:
        """Return whether any upstream auth method is configured."""
        return self._cfg.has_upstream_auth()

    def get_bearer_token(self, *, force_refresh: bool = False) -> str:
        """Return an upstream bearer token, refreshing OAuth tokens when needed."""
        # Prefer OAuth2 when credentials are configured because it supports auto-renewal.
        if self._cfg.has_upstream_oauth():
            return self._get_oauth_bearer_token(force_refresh=force_refresh)
        if self._cfg.has_static_upstream_token():
            return self._cfg.upstream_key
        raise RuntimeError(
            "missing upstream auth (configure SERPRO_LLM_* OAuth2 vars "
            "or SERPRO_LLM_ACCESS_TOKEN)"
        )

    def _get_oauth_bearer_token(self, *, force_refresh: bool = False) -> str:
        """Fetch or reuse a cached OAuth bearer token."""
        with self._lock:
            now = time.time()
            refresh_threshold = self._expires_at_epoch - max(0, self._cfg.upstream_oauth_refresh_skew_secs)
            if (
                not force_refresh
                and self._access_token
                and self._expires_at_epoch > 0
                and now < refresh_threshold
            ):
                return self._access_token

            token_payload = self._request_oauth_token()
            access_token = str(token_payload.get("access_token") or "").strip()
            if not access_token:
                raise RuntimeError("oauth_token_missing_access_token")

            expires_in_raw = token_payload.get("expires_in", 300)
            try:
                expires_in = int(float(expires_in_raw))
            except (TypeError, ValueError):
                expires_in = 300
            if expires_in <= 0:
                expires_in = 300

            self._access_token = access_token
            self._expires_at_epoch = time.time() + expires_in
            self._logger.log(
                "info",
                "oauth_token_refreshed",
                auth_mode=self.mode,
                expires_in=expires_in,
                refresh_skew_secs=self._cfg.upstream_oauth_refresh_skew_secs,
            )
            return self._access_token

    def _request_oauth_token(self) -> dict:
        """Request an OAuth token, retrying with body credentials if needed."""
        try:
            return self._request_oauth_token_once(use_basic_auth=True)
        except HTTPError as exc:
            # Some providers accept only credentials in the form body.
            if exc.code not in (400, 401):
                raise
            self._logger.log(
                "warn",
                "oauth_token_basic_auth_failed_retrying_with_body_credentials",
                status=exc.code,
            )
            return self._request_oauth_token_once(use_basic_auth=False)

    def _request_oauth_token_once(self, *, use_basic_auth: bool) -> dict:
        """Perform one OAuth token request using basic auth or body credentials."""
        form = {"grant_type": "client_credentials"}
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }

        if use_basic_auth:
            basic = base64.b64encode(
                f"{self._cfg.upstream_client_id}:{self._cfg.upstream_client_secret}".encode("utf-8")
            ).decode("ascii")
            headers["Authorization"] = f"Basic {basic}"
        else:
            form["client_id"] = self._cfg.upstream_client_id
            form["client_secret"] = self._cfg.upstream_client_secret

        req = Request(
            self._cfg.upstream_auth_url,
            data=urlencode(form).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=self._cfg.upstream_timeout_secs) as resp:
            return json.loads(resp.read().decode("utf-8"))
