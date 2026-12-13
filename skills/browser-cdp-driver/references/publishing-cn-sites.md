# Chinese Publishing Sites — Banked Playbook (verified Dec 2026)

All times CST (UTC+8). Always put English beside Chinese UI labels in user-facing instructions.

## CSDN (`blog.csdn.net` / `editor.csdn.net`)
- **Editor trap:** default rich-text editor pastes raw `##` / `**` as literal text. MUST use the Markdown editor: `https://editor.csdn.net/md` (or click **`⇄ 使用 MD 编辑器`**).
- **Login:** QR scan via CSDN app / WeChat, or SMS. Handoff to user.
- **Tags/topics:** pick existing tags; verify saved after publish.
- **Metrics:** public business-list API per user; per-post views visible on article page.

## Juejin 掘金 (`juejin.cn`)
- **Editor:** Markdown editor supported; paste `.md` directly.
- **Tag cap:** some accounts/posts are capped at **1 tag** (`你还能添加 0 个标签` — you can add 0 more tags). Don't fight the UI over extra tags.
- **Anti-bot:** logged-out GETs hit ByteDance `_wafchallengeid` SHA-256 PoW (`yp_metrics.py` solves this for read-only metrics). In a real browser, let the challenge finish naturally.
- **Metrics:** logged-out SSR hides per-post views; exposes author total `got_view_count`.

## Modb 墨天轮 (`modb.pro`)
- **Editor:** Markdown split-pane (left MD / right live preview) renders tables & images correctly.
- **Tags:** **Level-1 accounts CANNOT create new tags** (pink toast error) — pick existing tags like `数据库` (databases) / `向量数据库` (vector databases).
- **Autosave trap:** sidebar fields (**摘要 / 标签 / 原创 / 原文链接** — abstract / tags / original / source URL) **do NOT autosave** until you click Publish — re-verify them after any browser restart or draft reload.
- **Avatars:** profile avatar upload requires **JPG/PNG ≤ 100 KB** (`sips -Z 256 -s format jpeg -s formatOptions 82 in.png --out avatar.jpg`).
- **Images:** uploaded images go to AliyunOSS (`img.modb.pro`); verify HTTP 200 + byte size after publish.

## Zhihu 知乎 (`zhihu.com`)
- **Editor:** rich-text only (no native Markdown). Paste rendered HTML (`02_Crown精读_富文本.html`) or use CDP `ClipboardEvent('paste')` with `text/html` so headings/tables/code survive.
- **Login:** SMS / QR — handoff to user.

## OSChina 开源中国 / SegmentFault / 51CTO / Bilibili
- No public write APIs; browser login required (Bilibili needs phone signup + real-name for video).
- SegmentFault & OSChina support Markdown; 51CTO has MD + rich-text modes.
