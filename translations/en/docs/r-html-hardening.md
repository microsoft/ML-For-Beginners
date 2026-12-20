# Hardening generated R lesson HTML

The checked-in `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
and `lesson_12.html` embed Bootstrap 3.3.5 and jQuery UI 1.11.4 (lessons 1–2) or
1.13.2 (lessons 4, 11–12). These are local, targeted vendor patches, not an
upstream library upgrade. Existing license notices are retained.

After rendering any of their adjacent `.Rmd` files with `rmarkdown::render`, run
these commands from the repository root (Node.js 18 or later):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

The command processes the five explicit paths listed in the script. It preserves
line endings, lesson content, styles, navigation, and the embedded source-download
payload. Repeated application makes no changes. It validates every input before
writing, rejects unexpected Bootstrap code or missing/duplicate UI patch patterns,
and exits unsuccessfully rather than silently skipping a changed vendor bundle.
When rendering tools change these bundles, review their new code before updating
the expected hash or patch patterns. The Bootstrap SHA-256 fingerprint is checked
after normalizing CRLF to LF, so both render and checkout line endings work.

## Local patch policy

- UI tabs escape backslashes **before** punctuation. Legacy UI radio grouping
  compares DOM names literally instead of interpolating them into selectors,
  retaining existing form and no-form scope.
- Bootstrap alert, carousel, collapse, dropdown, modal, and tab targets use
  selector-only lookups instead of HTML-capable jQuery string construction.
  Tabs still accept existing DOM/jQuery targets.
- Tooltip/popover viewports and affix targets treat strings as selectors while
  retaining DOM, jQuery, and default window targets. Viewport callbacks still run
  once with the original context and argument; string results use selector-only
  lookup too.
- Legacy UI positioning treats string `of` targets as selectors, matching the
  newer bundled UI version. Both UI versions also use selector-only lookup for
  string `within` containers while preserving element, window, and document
  containers. Legacy positioning uses zero offsets for window/document
  containers, avoiding an element-only jQuery `offset()` call on those objects.
- Tooltip titles and popover titles/content are **text only**, including values
  from DOM attributes or callbacks, even when `html: true` or `data-html="true"`
  is supplied. Markup is displayed literally. Bootstrap's default tooltip/popover
  template construction is retained; custom templates remain trusted code.

These are defense-in-depth changes for the seven incomplete-escaping and thirty
Bootstrap DOM-handling high-severity findings, plus twelve medium-severity
viewport, affix, and legacy positioning findings. The closely related `within`
container handling is hardened too. No attacker-controlled input path has been
confirmed in these static pages. Already-guarded modern UI `of` handling and
fragment-only location navigation are unchanged; their eight alerts appear to
be false positives, not reasons to remove protective code. Passing these checks
does not establish CodeQL alert resolution; rerun CodeQL to confirm that
separately. No alerts are dismissed by this command.

## Validation

The dependency-free Node tests syntax-check actual inline JavaScript, compare
non-vendor content with Git `HEAD`, and check repeat application and rejection of
unexpected input. With Chrome or Edge installed, they also run the **actual
embedded vendor scripts** in headless Chromium: dangerous strings, literal
selector/radio names, ordinary target navigation, floating table of contents,
tooltip/popover text policy, viewport callbacks, affix options, positioning
targets/containers, and the source-download filename/payload.

The tests find standard Windows Chrome/Edge installations, or use the executable
path in `R_HTML_BROWSER`. Browser tests are explicitly skipped if none is found;
a skip is not browser validation. Browser harnesses and isolated profiles are
created under `.github\tests` and removed afterwards. The runner requires a
completed browser report within 40 seconds and terminates only processes using
its isolated profile, so background browser/crash-handler processes cannot keep
the test waiting indefinitely. R, R Markdown rendering, and CodeQL are not
invoked by this suite.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->