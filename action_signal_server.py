#!/usr/bin/env python3

import asyncio
import json
import os

from websockets.asyncio.server import broadcast, serve

SANDWICH_ALIASES = {
    "prawn": 1,
    "egg": 2,
    "blt": 3,
    "cheese": 4,
    "chicken": 5,
}


async def handle_connection(websocket):
    async for message in websocket:
        try:
            data = json.loads(message)
            if (
                isinstance(data, dict)
                and isinstance(data.get("sandwich"), str)
                and data["sandwich"] in SANDWICH_ALIASES
            ):
                data["sandwich"] = SANDWICH_ALIASES[data["sandwich"]]
            if (
                not isinstance(data, dict)
                or set(data) != {"nudge", "sandwich"}
                or type(data["nudge"]) is not int
                or type(data["sandwich"]) is not int
                or not 1 <= data["nudge"] <= 5
                or not 1 <= data["sandwich"] <= 5
            ):
                raise ValueError("expected a valid nudge number and sandwich number or alias")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            await websocket.send(json.dumps({"error": str(exc)}))
            continue

        print(json.dumps(data), flush=True)
        recipients = websocket.server.connections - {websocket}
        if not recipients:
            print("WARNING: No webpage connected to receive the action signal", flush=True)
        try:
            for signal_type in ("sandwich", "nudge"):
                broadcast(
                    recipients,
                    json.dumps({"type": signal_type, "value": data[signal_type]}),
                    raise_exceptions=True,
                )
        except ExceptionGroup as exc:
            print(f"ERROR broadcasting action signal: {exc!r}", flush=True)
            await websocket.send(json.dumps({"error": "failed to broadcast action signal"}))
            continue
        await websocket.send('{"status": "ok"}')


async def main():
    host = os.environ.get("ACTION_SIGNAL_HOST", "10.68.0.128")
    async with serve(handle_connection, host, 8765):
        print(f"Action signal server listening on ws://{host}:8765", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
