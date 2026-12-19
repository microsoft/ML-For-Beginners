# Mek generated R lesson HTML secure pass

Di files wey dem check in `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
plus `lesson_12.html` dey embed Bootstrap 3.3.5 and jQuery UI 1.11.4 (lessons 1–2) or
1.13.2 (lessons 4, 11–12). Na local vendor patches wey target specific things, no be
upgrade to upstream library. Dem still keep di existing license notices.

Afta you render any of dem adjacent `.Rmd` files wit `rmarkdown::render`, run
dese commands from di repository root (Node.js 18 or later):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Di command dey process di five specific paths wey dey listed for di script. E dey preserve
line endings, lesson content, styles, navigation, and di embedded source-download
payload. If you apply am again, e no go make any changes. E dey validate every input before
e write, reject unexpected Bootstrap code or missing/duplicate UI patch patterns,
and fail instead of quietly skipping vendor bundle wey don change.
When rendering tools change dese bundles, check di new code before you update
di expected hash or patch patterns. Di Bootstrap SHA-256 fingerprint dey checked
after e normalize CRLF to LF, so e go work wit line endings from both render and checkout.

## Policy for local patches

- UI tabs dey escape backslashes **before** punctuation. Legacy UI radio grouping
  dey compare DOM names as dem be instead of inserting dem inside selectors,
  and e still keep di existing form and no-form scope.
- Bootstrap alert, carousel, collapse, dropdown, modal, and tab targets dey use
  selector-only lookups instead of building jQuery strings wey fit contain HTML.
  Tabs still dey accept existing DOM/jQuery targets.
- Tooltip/popover viewports and affix targets dey treat strings as selectors, but dem still accept
  DOM, jQuery, and default window targets. Viewport callbacks still dey run
  once wit di original context and argument; string results dey use selector-only
  lookup too.
- Legacy UI positioning dey treat string `of` targets as selectors, just like di
  newer bundled UI version. Both UI versions dey also use selector-only lookup for
  string `within` containers, but dem still support element, window, and document
  containers. Legacy positioning dey use zero offsets for window/document
  containers, so e no go call jQuery wey only dey work for elements `offset()` on dose objects.
- Tooltip titles and popover titles/content **na text only**, including values
  from DOM attributes or callbacks, even when dem provide `html: true` or `data-html="true"`
  . Dem dey show markup exactly as e be. Bootstrap default tooltip/popover
  template construction dey remain; custom templates still be trusted code.

Dese na extra security changes for di seven findings about incomplete escaping and di thirty
high-severity findings about Bootstrap DOM handling, plus twelve medium-severity findings about
viewport, affix, and legacy positioning. Dem don also harden di closely related `within`
container handling. Dem never confirm any path wey attacker-controlled input fit take inside
dese static pages. Di handling for modern UI wey already get protection `of` and
navigation wey only use fragments no change; di eight alerts wey dem show look like
false positives, no be reason to remove protective code. Passing dese checks
no mean say CodeQL alerts don resolve; run CodeQL again to confirm dat
separately. Dis command no dey dismiss any alerts.

## Validation

Di Node tests wey no need dependencies dey check syntax for actual inline JavaScript, compare
content wey no be vendor code wit Git `HEAD`, and check say repeat application work and unexpected input get rejected.
If Chrome or Edge dey installed, dem go also run di **actual
embedded vendor scripts** inside headless Chromium: dangerous strings, literal
selector/radio names, normal target navigation, floating table of contents,
tooltip/popover text policy, viewport callbacks, affix options, positioning
targets/containers, and di source-download filename/payload.

Di tests dey find standard Windows Chrome/or Edge installations, or use di executable
path inside `R_HTML_BROWSER`. Dem go skip browser tests clearly if dem no find any;
skipping no mean say browser validation don happen. Dem dey create browser harnesses and isolated profiles
inside `.github\tests` and remove dem afterwards. Di runner need one
completed browser report within 40 seconds, and e go terminate only processes wey dey use
di isolated profile, so background browser/crash-handler processes no fit make
di test wait forever. Dis suite no dey run R, R Markdown rendering, or CodeQL.
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->