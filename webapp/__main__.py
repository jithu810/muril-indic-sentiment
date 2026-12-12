"""Start the demo site:  python -m webapp   ->   http://127.0.0.1:8000

The browser opens automatically once the model has loaded (set MSC_NO_BROWSER=1 to skip).
"""
import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn


def _open_when_ready(url: str, timeout: float = 300) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=2) as r:
                if r.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(1)


if __name__ == "__main__":
    port = int(os.getenv("MSC_PORT", "8000"))
    url = f"http://127.0.0.1:{port}"
    print(f"[webapp] starting on {url}  (loading the model takes ~30-60 s)")
    if os.getenv("MSC_NO_BROWSER") != "1":
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    # 127.0.0.1 only: the demo is reachable from this laptop, not from the network
    uvicorn.run("webapp.app:app", host="127.0.0.1", port=port, log_level="warning")
