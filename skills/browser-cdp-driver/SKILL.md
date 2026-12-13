---
name: browser-cdp-driver
description: Drive Microsoft Edge / Google Chrome via the Chrome DevTools Protocol (CDP) using zero-dependency Python stdlib — headless screenshots, console-marker autotests, JS evaluation, clicking, form filling, file uploads, and user-assisted publishing (QR login / SMS / slider CAPTCHA handoff). Use whenever asked to test a web page, take a browser screenshot, automate a website without an API, or publish articles to sites that lack a write API (CSDN, Juejin, Zhihu, Modb, etc.).
---

# Browser CDP Driver (Edge / Chrome)

Zero-dependency Python 3 stdlib WebSocket client (`scripts/cdp_driver.py`) for driving Edge/Chrome over `--remote-debugging-port`. Verified on macOS Edge (`/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge`) and headless Linux Chromium.

## Hard rules (user-mandated)
1. **User does QR login, SMS codes & CAPTCHAs.** NEVER attempt to bypass CAPTCHAs, WAFs on interactive login, or 2FA. Open the login page, hand control to the user, and wait for their "logged in / captcha done" word (or poll a logged-in DOM selector).
2. **Double-check content before publishing.** Verify every number, table, code block, DOI, and image against the authoritative source **twice** (automated parity audit + independent re-read) before clicking Publish.
3. **Chinese translation PDFs stay LOCAL on Mac Desktop ONLY** (user ruling 2026-12-11). Never upload translated PDFs anywhere; publish only Chinese 精读 articles linking the English Zenodo PDFs.
4. **Nothing public without explicit user word.** Drafting/previewing in the browser is fine; clicking final Publish/Send requires the user's go-ahead for that item.

## Quick start
```bash
PY=/opt/homebrew/bin/python3
DRV=~/yp_ann/skills/browser-cdp-driver/scripts/cdp_driver.py

# 1. Headless screenshot + wait for a console marker (e.g. game autotests)
$PY $DRV shot "http://127.0.0.1:8080/?autotest=absorb" /tmp/shot.png --marker QC_ABSORB_OK --timeout 30 --extra 1.5

# 2. Launch a persistent VISIBLE Edge window (for user login / QR scan / CAPTCHA)
$PY $DRV launch "https://editor.csdn.net/md" --port 9333 --profile /tmp/yp_cdp_pub --visible

# 3. Inspect page / run JS / click / fill / upload in that window
$PY $DRV eval "document.title" --port 9333
$PY $DRV click "button.publish" --port 9333
$PY $DRV fill "#title" "文章标题" --port 9333
$PY $DRV upload "input[type=file]" "/Users/mac/Desktop/fig.png" --port 9333
$PY $DRV shot "" /tmp/state.png --port 9333          # screenshot current visible tab
```

## Workflow for publishing to API-less sites
1. **Verify source twice** (hashes + automated parity check + visual read).
2. **Launch visible Edge** (`launch --visible --port 9333`) on the site's editor/login URL.
3. **Handoff:** tell the user exactly what to scan/solve; wait for confirmation (or poll `eval` for the editor selector).
4. **Fill & preview:** use `fill` / `eval` (for rich-text/Monaco/CodeMirror editors, set value via native setter + dispatch `input`/`change` events, or use site-specific markdown mode — see `references/publishing-cn-sites.md`).
5. **Visual QA before publish:** take a screenshot (`shot`) of the filled editor/preview and inspect it.
6. **Publish & verify:** click Publish (with user's approval), wait for the live URL, `curl`/fetch the live page HTTP 200 + key strings, then add the URL to the metrics registry (`~/yp_ann/metrics/yp_metrics.py` `CN_POSTS`).

## Operational gotchas (learned the hard way)
- **Port hygiene:** check `lsof -nP -iTCP:9333 -sTCP:LISTEN` before launching; kill orphaned headless Edge processes from crashed runs so you never attach to a stale browser.
- **Background throttling:** occluded/headless tabs throttle `requestAnimationFrame`; games/benchmarks must pre-bake or use watchdog timers.
- **Module cache:** local dev servers must send `Cache-Control: no-store` and strip `If-Modified-Since`/`If-None-Match` so ES module imports never mix old/new versions.
- **File uploads:** HTML `<input type=file>` cannot be set via JS `.value` — use `DOM.setFileInputFiles` (`upload` command) or the native file-picker path.
- **Site quirks:** read `references/publishing-cn-sites.md` before driving CSDN, Juejin 掘金, Modb 墨天轮, or Zhihu 知乎.
