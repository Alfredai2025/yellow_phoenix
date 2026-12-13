#!/usr/bin/env python3
"""cdp_driver.py — zero-dependency Chrome/Edge DevTools Protocol driver (Python 3 stdlib only).

Commands:
  shot <url> <out.png> [--marker TXT] [--timeout S] [--extra S] [--width W] [--height H] [--port P]
  launch <url> [--port P] [--profile DIR] [--visible] [--width W] [--height H]
  attach [--port P] [--match SUBSTR]          # list matching page targets
  eval <js> [--port P] [--match SUBSTR]       # Runtime.evaluate (awaitPromise + returnByValue)
  click <css_selector> [--port P] [--match SUBSTR]
  fill <css_selector> <text> [--port P] [--match SUBSTR]
  upload <css_selector> <abs_filepath> [--port P] [--match SUBSTR]
  wait <js_truthy_expr> [--port P] [--match SUBSTR] [--timeout S]

Edge binary defaults to macOS Edge; override with EDGE_BIN env var (e.g. /usr/bin/chromium).
"""
import argparse, base64, json, os, shutil, socket, struct, subprocess, sys, time, urllib.request
from urllib.parse import urlparse

EDGE = os.environ.get("EDGE_BIN", "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")


def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("websocket closed")
        buf += chunk
    return buf


def ws_send(sock, payload: bytes):
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack(">H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack(">Q", n))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def ws_recv(sock):
    b1, b2 = _recv_exact(sock, 2)
    op = b1 & 0x0F
    n = b2 & 0x7F
    if n == 126:
        n = struct.unpack(">H", _recv_exact(sock, 2))[0]
    elif n == 127:
        n = struct.unpack(">Q", _recv_exact(sock, 8))[0]
    if b2 & 0x80:
        mask = _recv_exact(sock, 4)
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(_recv_exact(sock, n)))
    else:
        data = _recv_exact(sock, n)
    if op == 8:
        raise ConnectionError("websocket close frame")
    if op == 9:  # ping -> pong
        hdr = bytearray([0x8A, 0x80 | len(data)]) + os.urandom(4)
        sock.sendall(bytes(hdr) + data)
        return ws_recv(sock)
    return data


class CDP:
    def __init__(self, ws_url, timeout=15):
        u = urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\n"
               f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.sock.recv(4096)
        self.mid = 0
        self.events = []

    def call(self, method, params=None):
        self.mid += 1
        mid = self.mid
        ws_send(self.sock, json.dumps({"id": mid, "method": method, "params": params or {}}).encode())
        while True:
            msg = json.loads(ws_recv(self.sock))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method}: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)

    def drain(self):
        self.sock.settimeout(0.05)
        try:
            while True:
                self.events.append(json.loads(ws_recv(self.sock)))
        except Exception:
            pass
        finally:
            self.sock.settimeout(15)

    def eval(self, expr, await_promise=True):
        r = self.call("Runtime.evaluate", {
            "expression": expr, "awaitPromise": await_promise, "returnByValue": True,
        })
        if "exceptionDetails" in r:
            desc = r["exceptionDetails"].get("exception", {}).get("description", r["exceptionDetails"].get("text"))
            raise RuntimeError(f"JS exception: {desc}")
        return r.get("result", {}).get("value")

    def wait_js(self, expr, timeout=20):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.eval(expr, await_promise=False):
                    return True
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(f"wait_js timed out: {expr}")

    def click(self, sel):
        return self.eval(f"""(() => {{
          const el = document.querySelector({json.dumps(sel)});
          if (!el) return 'NOT_FOUND:' + {json.dumps(sel)};
          el.scrollIntoView({{block:'center'}}); el.click(); return 'CLICKED';
        }})()""", await_promise=False)

    def fill(self, sel, text):
        return self.eval(f"""(() => {{
          const el = document.querySelector({json.dumps(sel)});
          if (!el) return 'NOT_FOUND:' + {json.dumps(sel)};
          el.focus();
          const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
          const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
          if (setter) setter.call(el, {json.dumps(text)}); else el.value = {json.dumps(text)};
          el.dispatchEvent(new Event('input', {{bubbles:true}}));
          el.dispatchEvent(new Event('change', {{bubbles:true}}));
          return 'FILLED:' + el.value.length;
        }})()""", await_promise=False)

    def upload(self, sel, path):
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        doc = self.call("DOM.getDocument", {"depth": -1})
        node = self.call("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": sel})
        if not node.get("nodeId"):
            raise RuntimeError(f"upload input not found: {sel}")
        self.call("DOM.setFileInputFiles", {"files": [path], "nodeId": node["nodeId"]})
        return "UPLOADED:" + path

    def screenshot(self, out_png):
        r = self.call("Page.captureScreenshot", {"format": "png"})
        with open(out_png, "wb") as f:
            f.write(base64.b64decode(r["data"]))
        return out_png

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def list_pages(port):
    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5))
    return [t for t in tabs if t.get("type") == "page"]


def connect(port, match="", retries=20):
    for _ in range(retries):
        pages = list_pages(port)
        if match:
            pages = [p for p in pages if match in p.get("url", "") or match in p.get("title", "")]
        else:
            pages = [p for p in pages if p.get("url") and not p["url"].startswith(("about:", "chrome:", "edge:"))]
        if pages:
            return CDP(pages[0]["webSocketDebuggerUrl"])
        time.sleep(0.25)
    raise RuntimeError(f"no matching page on port {port} (match={match!r})")


def launch(url, port, profile, visible, width, height):
    if not visible:
        shutil.rmtree(profile, ignore_errors=True)
    args = [EDGE] + ([] if visible else ["--headless=new", "--no-sandbox", "--mute-audio"]) + [
        f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
        f"--window-size={width},{height}", "--no-first-run", "about:blank"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while time.time() - t0 < 15:
            try:
                pages = list_pages(port)
                if pages:
                    if url != "about:blank":
                        cdp = CDP(pages[0]["webSocketDebuggerUrl"])
                        cdp.call("Page.enable")
                        cdp.call("Page.navigate", {"url": url})
                    return proc
            except Exception:
                pass
            time.sleep(0.25)
        raise RuntimeError("Edge did not open CDP port in 15s")
    except Exception:
        proc.terminate()
        raise


def main():
    ap = argparse.ArgumentParser(description="Zero-dependency Edge/Chrome CDP driver")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("shot")
    p.add_argument("url"); p.add_argument("out")
    p.add_argument("--marker", default=""); p.add_argument("--timeout", type=float, default=25)
    p.add_argument("--extra", type=float, default=0.5); p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800); p.add_argument("--port", type=int, default=9333)

    p = sub.add_parser("launch")
    p.add_argument("url"); p.add_argument("--port", type=int, default=9333)
    p.add_argument("--profile", default="/tmp/yp_cdp_profile"); p.add_argument("--visible", action="store_true")
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=860)

    for name in ("attach", "eval", "click", "fill", "upload", "wait"):
        p = sub.add_parser(name)
        p.add_argument("args", nargs="*")
        p.add_argument("--port", type=int, default=9333); p.add_argument("--match", default="")
        p.add_argument("--timeout", type=float, default=20)

    a = ap.parse_args()
    if a.cmd == "launch":
        proc = launch(a.url, a.port, a.profile, a.visible, a.width, a.height)
        print(f"LAUNCHED pid={proc.pid} port={a.port} visible={a.visible}")
        return

    if a.cmd == "shot" and not a.url and a.port:
        cdp = connect(a.port)
        cdp.screenshot(a.out)
        print(f"SCREENSHOT_SAVED {a.out}")
        return

    if a.cmd == "shot":
        launch(a.url, a.port, "/tmp/yp_cdp_shot_profile", False, a.width, a.height)
        cdp = connect(a.port)
        cdp.call("Runtime.enable"); cdp.call("Page.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", {
            "width": a.width, "height": a.height, "deviceScaleFactor": 1, "mobile": a.width < 700})
        if a.url != "about:blank":
            cdp.call("Page.navigate", {"url": a.url})
        found = not a.marker
        t0 = time.time()
        cdp.sock.settimeout(0.25)
        while time.time() - t0 < a.timeout:
            cdp.drain()
            for ev in cdp.events:
                if ev.get("method") == "Runtime.consoleAPICalled":
                    txt = " ".join(str(x.get("value", x.get("description", ""))) for x in ev["params"].get("args", []))
                    if any(k in txt for k in ("QC_", "Error", "error", "Uncaught")):
                        print("CONSOLE:", txt, flush=True)
                    if a.marker and a.marker in txt:
                        found = True
                elif ev.get("method") == "Runtime.exceptionThrown":
                    d = ev["params"]["exceptionDetails"]
                    print("JS_EXCEPTION:", d.get("exception", {}).get("description", d.get("text")), flush=True)
            cdp.events.clear()
            if found:
                break
            time.sleep(0.1)
        time.sleep(a.extra)
        cdp.sock.settimeout(15)
        cdp.screenshot(a.out)
        print(f"SCREENSHOT_SAVED {a.out} marker_found={found}")
        return

    cdp = connect(a.port, a.match)
    if a.cmd == "attach":
        print(json.dumps([{k: p.get(k) for k in ("id", "title", "url")} for p in list_pages(a.port)], ensure_ascii=False, indent=1))
    elif a.cmd == "eval":
        print(json.dumps(cdp.eval(a.args[0]), ensure_ascii=False))
    elif a.cmd == "click":
        print(cdp.click(a.args[0]))
    elif a.cmd == "fill":
        print(cdp.fill(a.args[0], a.args[1]))
    elif a.cmd == "upload":
        print(cdp.upload(a.args[0], a.args[1]))
    elif a.cmd == "wait":
        cdp.wait_js(a.args[0], a.timeout)
        print("WAIT_OK")


if __name__ == "__main__":
    main()
