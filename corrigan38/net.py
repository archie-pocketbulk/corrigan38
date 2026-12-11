"""HTTP with retries: network errors, 429 and 5xx back off; 401, 402 and 403 stop at once."""

import time

import httpx

http = httpx.Client(timeout=httpx.Timeout(300, connect=20))
REFUSED = {401: "the key was refused", 402: "the account is out of credit", 403: "access denied"}
ATTEMPTS = 6


def request(
    method: str,
    url: str,
    key: str | None,
    label: str,
    accept: tuple = (),
    retry: tuple = (),
    **kwargs,
) -> httpx.Response:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    failure = ""
    for attempt in range(ATTEMPTS):
        try:
            response = http.request(method, url, headers=headers, **kwargs)
        except httpx.TransportError as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            status = response.status_code
            if status in REFUSED:
                raise SystemExit(f"{label}: {REFUSED[status]} ({status})")
            if status < 400 or status in accept:
                return response
            failure = f"{status} {response.text[:300]}"
            if status != 429 and status < 500 and status not in retry:
                raise SystemExit(f"{label} said {failure}")
        if attempt < ATTEMPTS - 1:
            time.sleep(min(60, 2**attempt))
    raise SystemExit(f"{label} kept failing: {failure}")
