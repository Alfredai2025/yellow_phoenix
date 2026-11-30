#!/usr/bin/env python3
from weasyprint import HTML
from pathlib import Path

dst = Path("/Users/mac/Desktop/YPPhone_iOS_Build_Writeup.pdf")

html_doc = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>YPPhone iOS Build Write-up</title>
<style>
  @page { size: letter; margin: 0.7in; }
  body { font-family: "Helvetica Neue", "Arial", sans-serif; font-size: 10.5pt; line-height: 1.45; color: #222; }
  h1 { font-size: 22pt; border-bottom: 2px solid #333; padding-bottom: 6px; margin-top: 0; }
  h2 { font-size: 14pt; margin-top: 22px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }
  h3 { font-size: 11.5pt; margin-top: 16px; }
  code, pre { font-family: "Menlo", "Consolas", monospace; font-size: 9pt; }
  pre { background: #f5f5f5; padding: 10px; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; word-wrap: break-word; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; }
  th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; vertical-align: top; }
  th { background: #f0f0f0; }
  .note { background: #fffbe6; border-left: 4px solid #f0c040; padding: 8px 12px; margin: 12px 0; }
  .path { font-family: monospace; font-size: 9.5pt; color: #055; }
</style>
</head>
<body>

<h1>YPPhone iOS Build Write-up</h1>
<p><strong>Project:</strong> Yellow Phoenix iPhone client<br>
<strong>Location:</strong> <span class="path">/Users/mac/Desktop/Phoenix All Folders/YPPhone_Code_txt/</span><br>
<strong>Generated:</strong> 2026-08-12</p>

<h2>1. Overview</h2>
<p>YPPhone is a SwiftUI iOS application that embeds the Yellow Phoenix Rust core
(<code>libpams</code>) as an <strong>XCFramework</strong> and runs exact cell-ID
lookups against bundled paper indexes on an iPhone.</p>

<p>This is <strong>not</strong> a free-text semantic search UI in the conventional
sense. The current query screen uses the <code>yp_flat</code> exact-cell engine:
the user enters a numeric cell ID and the app returns the stored hash and title
for that exact record. A benchmark tab supports measuring lookup latency across
1K–100K+ random queries.</p>

<h2>2. High-level architecture</h2>
<pre>
+------------+     SwiftUI      +----------------+     Bridging Header     +----------------+
|  YPPhone   | &lt;--------------&gt; |   YPBridge     | &lt;---------------------&gt; |  YPCore.xcframework  |
|   app      |   @EnvironmentObject  | (Swift)        |   #import "YPCore.h"    |  libpams.a (iOS)     |
+------------+                  +----------------+                         |  (Rust FFI)          |
     |                                                                      +----------------+
     |                                                                                |
     |                              Bundle resources (.bin indexes)                   |
     v                                                                                v
+-------------+  Search / Benchmark / Data tabs                              yp_flat_init()
|  Screens    |                                                              yp_flat_build_from_file()
+-------------+                                                              yp_flat_query()
</pre>

<h2>3. Build pipeline</h2>
<ol>
<li><strong>Cross-compile Rust core.</strong> The <code>mirror_mesh</code> crate
(crate type <code>staticlib</code> or extracted from existing <code>cdylib</code>
build) is compiled for:
<ul>
<li><code>aarch64-apple-ios</code> (physical iPhone)</li>
<li><code>aarch64-apple-ios-simulator</code> (Simulator)</li>
</ul>
</li>
<li><strong>Generate C header.</strong> The FFI header
<code>YPCore.h</code> exposes all <code>yp_*</code>, <code>crystal_*</code>,
<code>kernel_*</code>, <code>hologram_*</code>, and <code>mirror_mesh_*</code>
symbols. This header was placed in the framework's Headers path.</li>
<li><strong>Package as XCFramework.</strong> The two static libraries plus the
header are bundled into <code>YPCore.xcframework</code> with slices for
<code>ios-arm64</code> and <code>ios-arm64-simulator</code>.</li>
<li><strong>Link in Xcode.</strong> The XCFramework is added to the
<code>YPPhone</code> target's <strong>Frameworks</strong> and
<strong>Embed Frameworks</strong> build phases.</li>
<li><strong>Swift bridging.</strong> <code>Bridging-Header.h</code> contains a
single line: <code>#import "YPCore.h"</code>, making the C FFI callable from
Swift.</li>
</ol>

<h2>4. Xcode project structure</h2>
<p><strong>Project file:</strong> <span class="path">YPPhone.xcodeproj/project.pbxproj</span></p>

<table>
<tr><th>File</th><th>Purpose</th></tr>
<tr><td><code>YPPhoneApp.swift</code></td><td>App entry point; creates and injects <code>YPBridge</code>.</td></tr>
<tr><td><code>ContentView.swift</code></td><td>Tab bar root: Search / Benchmark / Data.</td></tr>
<tr><td><code>YPBridge.swift</code></td><td>Swift wrapper around the Rust flat-array FFI; observable object.</td></tr>
<tr><td><code>SearchScreen.swift</code></td><td>Cell-ID lookup UI.</td></tr>
<tr><td><code>BenchmarkScreen.swift</code></td><td>Random-query benchmark with P50/P99/memory metrics.</td></tr>
<tr><td><code>DataScreen.swift</code></td><td>Switch between bundled real and synthetic datasets.</td></tr>
<tr><td><code>YPCore.h</code></td><td>C FFI header (857 lines).</td></tr>
<tr><td><code>Bridging-Header.h</code></td><td>Single-line bridge to YPCore.h.</td></tr>
</table>

<h2>5. YPBridge: the Swift-to-Rust interface</h2>
<p><code>YPBridge</code> is an <code>ObservableObject</code>. On init it loads the
real-paper dataset on a background queue:</p>

<pre>
yp_flat_init()
yp_flat_build_from_file(path, n)   // load exam_106k.bin
yp_flat_query(cellId)              // exact lookup
yp_flat_stats()                    // JSON stats: hits, misses, avg_time_ns, ...
yp_flat_free_string(cstr)          // free returned C strings
</pre>

<p>It exposes a <code>DataSource</code> enum with four choices:</p>

<table>
<tr><th>Source</th><th>Bundle file</th><th>Papers</th></tr>
<tr><td><code>.real</code></td><td><code>exam_106k.bin</code></td><td>106,000</td></tr>
<tr><td><code>.synthetic5m</code></td><td><code>synthetic_5m.bin</code></td><td>5,000,000</td></tr>
<tr><td><code>.synthetic10m</code></td><td><code>synthetic_10m.bin</code></td><td>10,000,000</td></tr>
<tr><td><code>.synthetic20m</code></td><td><code>synthetic_20m.bin</code></td><td>20,000,000</td></tr>
</table>

<p>The real-paper source also loads <code>exam_106k.json</code> for titles.
Synthetic sources display <code>"Synthetic paper \(cellId)"</code>.</p>

<h2>6. App screens</h2>

<h3>Search</h3>
<ul>
<li>Number pad input for cell ID.</li>
<li>Validates range against <code>bridge.totalPapers</code>.</li>
<li>Calls <code>bridge.query(cellId:)</code> → returns hash hex + title.</li>
<li>Shows a source banner (🟢 REAL / 🟠 SYNTHETIC).</li>
</ul>

<h3>Benchmark</h3>
<ul>
<li>Preset buttons: 1K, 10K, 100K, Max.</li>
<li>Runs random cell-ID queries on a background queue.</li>
<li>Collects P50 and P99 microseconds, hit/miss counts, memory bytes.</li>
<li>Saves results to <code>Documents/latest_benchmark.json</code>.</li>
</ul>

<h3>Data</h3>
<ul>
<li>Shows current source and loaded paper count + memory.</li>
<li>Lets user switch to any bundled source.</li>
<li>Sources not present in the app bundle show "NOT BUNDLED".</li>
</ul>

<h2>7. Bundled resources</h2>
<p>From the Xcode project references:</p>
<ul>
<li><code>YPCore.xcframework</code> — Rust core static library.</li>
<li><code>MiniLM.mlpackage</code> — On-device Core ML sentence encoder.</li>
<li><code>MiniLM_tokenizer/</code> — <code>tokenizer.json</code>,
    <code>tokenizer_config.json</code>, <code>config.json</code>.</li>
<li><code>exam_106k.bin</code>, <code>exam_106k.json</code>,
    <code>exam_106k.provenance.json</code> — real paper flat index + metadata.</li>
<li><code>itq256.json</code> — ITQ model config for 256-bit hashes.</li>
<li><code>synthetic_5m.bin</code>, <code>synthetic_10m.bin</code>,
    <code>synthetic_20m.bin</code> — synthetic scale datasets.</li>
</ul>

<div class="note">
<strong>Note:</strong> The exported <code>YPPhone_Code_txt</code> folder contains
text versions of the source files and the XCFramework's <code>Info.plist</code>,
but the actual compiled <code>libpams.a</code> binaries and the large
<code>.bin</code> index files are not stored in this export.
</div>

<h2>8. What works vs. what is latent</h2>

<table>
<tr><th>Capability</th><th>Status</th></tr>
<tr><td>Exact cell-ID lookup via <code>yp_flat</code></td><td>✅ Wired and working</td></tr>
<tr><td>Real 106K paper dataset</td><td>✅ Bundled and titled</td></tr>
<tr><td>Synthetic 5M/10M/20M datasets</td><td>✅ Referenced, loadable if bundled</td></tr>
<tr><td>Benchmark P50/P99/memory</td><td>✅ Implemented</td></tr>
<tr><td>On-device MiniLM encoding</td><td>⚠️ Bundled but not called by current search screen</td></tr>
<tr><td>Semantic nearest-neighbor search</td><td>⚠️ Not implemented in this UI; requires HNSW/flat-rerank wiring</td></tr>
<tr><td>Trinity / holographic / autonomic layers</td><td>❌ Not wired on iOS</td></tr>
</table>

<h2>9. Key file paths</h2>
<ul>
<li><span class="path">/Users/mac/Desktop/Phoenix All Folders/YPPhone_Code_txt/</span></li>
<li><span class="path">YPPhone.xcodeproj/project.pbxproj</span></li>
<li><span class="path">YPPhone/YPBridge.swift</span></li>
<li><span class="path">YPPhone/SearchScreen.swift</span></li>
<li><span class="path">YPPhone/BenchmarkScreen.swift</span></li>
<li><span class="path">YPPhone/DataScreen.swift</span></li>
<li><span class="path">YPPhone/YPCore.h</span></li>
<li><span class="path">YPPhone/Bridging-Header.h</span></li>
<li><span class="path">YPCore.xcframework/Info.plist</span></li>
</ul>

<h2>10. Summary</h2>
<p>YPPhone is a working iOS wrapper around the Yellow Phoenix Rust core. It
demonstrates cross-compiling <code>libpams</code> for iOS, exposing it through a
SwiftUI app, and benchmarking exact cell-ID lookups on real and synthetic
multi-million-paper flat indexes. The current UI uses the <code>yp_flat</code>
engine only; the bundled MiniLM CoreML model and tokenizer are present but not
yet integrated into the query flow.</p>

</body>
</html>
"""

HTML(string=html_doc).write_pdf(str(dst))
print(f"PDF written: {dst}")
print(f"Size: {dst.stat().st_size} bytes")
