from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local HLPW6 AI/ML dashboard")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--offline", action="store_true", help="Never download reference profiles")
    parser.add_argument("--allow-demo", action="store_true", help="Also accept demonstration ZIPs")
    arguments = parser.parse_args()
    os.umask(0o077)
    if arguments.offline:
        os.environ["HLPW6_DASHBOARD_OFFLINE"] = "1"
    if arguments.allow_demo:
        os.environ["HLPW6_DASHBOARD_ALLOW_DEMO"] = "1"
    uvicorn.run(
        "hlpw6_dashboard.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=arguments.port,
        proxy_headers=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
