import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps/browser"))
import websocket


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--debug-port", type=int, default=9234)
    args = parser.parse_args()
    base = "http://127.0.0.1:" + str(args.port)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        with opener.open(base + path) as response:
            return json.load(response)

    state = get("/api/state")
    assert state["run"] is None
    episodes = get("/api/episodes")
    assert episodes["total"] == len(episodes["episodes"]) == 1839
    for path, payload in [
        ("/api/run", {"episode_id": "7", "preset": "r2"}),
        ("/api/step", {"components": []}),
    ]:
        request = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            opener.open(request)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("Algorithm configuration was accepted")
    for path in ["/cache/../.env.local", "/%2e%2e/.env.local", "/api/presets"]:
        try:
            opener.open(base + path)
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
        else:
            raise AssertionError("Unexpected file or preset endpoint")
    with opener.open("http://127.0.0.1:" + str(args.debug_port) + "/json/list") as response:
        pages = json.load(response)
    ws = websocket.create_connection(
        next((p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page")),
        timeout=30,
        suppress_origin=True,
    )
    serial = 0
    errors = []

    def call(method, params=None):
        nonlocal serial
        serial += 1
        current = serial
        ws.send(json.dumps(dict(id=current, method=method, params=params or {})))
        while True:
            result = json.loads(ws.recv())
            if result.get("method") == "Runtime.exceptionThrown":
                errors.append(result["params"])
            if result.get("id") == current:
                assert "error" not in result, result
                return result.get("result", {})

    def evaluate(expression):
        result = call(
            "Runtime.evaluate", dict(expression=expression, awaitPromise=True, returnByValue=True)
        )
        assert "exceptionDetails" not in result, result
        return result["result"].get("value")

    call("Runtime.enable")
    call("Page.enable")
    call("Page.navigate", dict(url=base))
    evaluate("new Promise(r=>setTimeout(r,1500))")
    assert evaluate("document.querySelectorAll('.episode').length") == 1839
    assert evaluate("document.querySelectorAll('select').length") == 0
    evaluate(
        "document.querySelector('.episode').click(); document.getElementById('new').click(); new Promise(r=>setTimeout(r,600))"
    )
    state = get("/api/state")
    assert state["status"] == "ready"
    assert state["run"]["provenance"]["algorithm"] == "qj_r3_fork_b_dynamic_reference_guard"
    assert state["run"]["trace"]["high_level_trace"] == []
    assert evaluate("document.getElementById('play').disabled") == False
    assert evaluate("document.getElementById('rewind').disabled") == True
    assert get("/api/export")["id"] == state["run"]["id"]
    screenshot = call("Page.captureScreenshot", dict(format="png", captureBeyondViewport=False))
    (ROOT / "validation/artifacts/website-desktop.png").write_bytes(
        base64.b64decode(screenshot["data"])
    )
    call(
        "Emulation.setDeviceMetricsOverride",
        dict(width=390, height=844, deviceScaleFactor=1, mobile=True),
    )
    evaluate("window.dispatchEvent(new Event('resize')); new Promise(r=>setTimeout(r,300))")
    screenshot = call("Page.captureScreenshot", dict(format="png", captureBeyondViewport=False))
    (ROOT / "validation/artifacts/website-mobile.png").write_bytes(
        base64.b64decode(screenshot["data"])
    )
    assert not errors, errors
    report = dict(
        status="passed",
        episodes=1839,
        checks=[
            "all dataset episodes",
            "no algorithm selectors",
            "rejected algorithm parameters",
            "fresh empty run",
            "fixed final Agent",
            "export",
            "path containment",
            "desktop and mobile render",
            "no browser runtime errors",
        ],
        scope="Live HTTP server and Chromium; no paid API or navigation job launched by this browser smoke test.",
    )
    (ROOT / "validation/website.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    ws.close()


if __name__ == "__main__":
    main()
