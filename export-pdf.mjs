// Builds pdf/readme.pdf from the English lessons listed in docs/_sidebar.md.
// Run it with `npm run convert`. It needs an installed Google Chrome or
// Microsoft Edge, or a Chromium-based browser path in PDF_BROWSER_PATH.
//
// Generated translations (any `translations` or `translated_images` folder)
// are never read, linked, loaded or requested. Lesson HTML is parsed with
// parse5 and rebuilt without scripts, comments or other active content, and
// the page runs with JavaScript disabled. The browser only receives the export
// page and local English images; every other request is blocked.

import { readFileSync, statSync, mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Marked } from 'marked';
import { defaultTreeAdapter as tree, html as htmlSpec, parseFragment, serialize } from 'parse5';

export const REPO_ROOT = path.dirname(fileURLToPath(import.meta.url));
export const REPO_URL = 'https://github.com/microsoft/ML-For-Beginners';
const SOURCE_URL = `${REPO_URL}/blob/main/`;
// A reserved .invalid host: requests to it are answered by the exporter only.
export const DOC_ORIGIN = 'https://ml-for-beginners.invalid';
const DOC_URL = `${DOC_ORIGIN}/index.html`;
const FILE_PREFIX = '/files/';

export const CONFIG = Object.freeze({
  contents: ['docs/_sidebar.md'],
  output: 'pdf/readme.pdf',
  emulateMedia: 'print',
  viewport: { width: 1200, height: 1000 },
  pdfOptions: { format: 'A4', margin: { top: '100px', bottom: '100px' } },
});

const EXCLUDED_FOLDERS = new Set(['translations', 'translated_images']);
const IMAGE_TYPES = Object.freeze({
  '.gif': 'image/gif',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.webp': 'image/webp',
});
const BLOCKED_TAGS = new Set([
  'audio', 'base', 'embed', 'frame', 'frameset', 'iframe', 'link', 'meta', 'noscript',
  'object', 'script', 'source', 'style', 'template', 'track', 'video',
]);
const URL_ATTRIBUTES = new Set([
  'action', 'background', 'formaction', 'href', 'poster', 'src', 'srcset', 'xlink:href',
]);
// Names that a parser accepts but no real element or attribute uses, such as "scr<script".
const SAFE_TAG_NAME = /^[a-z][a-z0-9-]*$/i;
const SAFE_ATTRIBUTE_NAME = /^[a-z_][\w.:-]*$/i;
const NAMED_ENTITIES = { amp: '&', apos: "'", gt: '>', lt: '<', nbsp: '\u00a0', quot: '"' };

const STYLES = `
  body { font-family: "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         font-size: 11pt; line-height: 1.5; color: #1f2328; margin: 0 48px; }
  h1, h2, h3, h4, h5, h6 { line-height: 1.25; break-after: avoid; }
  .cover { padding-top: 30%; text-align: center; break-after: page; }
  .toc ol { list-style: none; padding-left: 0; }
  .toc ol ol { padding-left: 1.5em; margin-bottom: 0.6em; }
  .toc-part { font-weight: 600; }
  .lesson { break-before: page; }
  .part-title { font-size: 1.2em; letter-spacing: 0.03em; color: #57606a;
                border-bottom: 1px solid #d0d7de; padding-bottom: 4px; }
  a { color: #0550ae; }
  img { max-width: 100%; height: auto; break-inside: avoid; }
  .image-placeholder { font-style: italic; color: #57606a; }
  code, pre { font-family: Consolas, "Cascadia Mono", "Liberation Mono", Menlo, monospace; font-size: 9pt; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; border: 1px solid #d0d7de; border-radius: 4px;
        padding: 8px 12px; }
  :not(pre) > code { border: 1px solid #d0d7de; border-radius: 3px; padding: 0 3px; }
  blockquote { margin-left: 0; padding-left: 12px; border-left: 4px solid #d0d7de; color: #57606a; }
  table { border-collapse: collapse; margin: 8px 0; max-width: 100%; font-size: 8.5pt; }
  th, td { border: 1px solid #d0d7de; padding: 3px 6px; vertical-align: top; overflow-wrap: anywhere; }
  tr { break-inside: avoid; }
`;

function toPosix(value) {
  return String(value).replace(/\\/g, '/');
}

/** True when a repository path is inside a generated translation folder. */
export function isExcludedPath(repoPath) {
  return toPosix(repoPath)
    .split('/')
    .some((part) => EXCLUDED_FOLDERS.has(part.toLowerCase()));
}

/**
 * Resolves a link target against the repository file that contains it.
 * Returns a repository-relative POSIX path, or null when it leaves the repository.
 */
export function resolveRepoPath(fromFile, target) {
  const clean = toPosix(target);
  if (!clean || clean.includes('\0')) return null;
  const joined = clean.startsWith('/')
    ? clean.slice(1)
    : path.posix.join(path.posix.dirname(toPosix(fromFile)), clean);
  const normal = path.posix.normalize(joined || '.').replace(/(.)\/$/, '$1');
  if (normal === '..' || normal.startsWith('../') || path.posix.isAbsolute(normal)) return null;
  return normal;
}

function decodeEntities(value) {
  return String(value).replace(/&(#x[0-9a-f]+|#[0-9]+|[a-z]+);/gi, (match, entity) => {
    if (entity[0] !== '#') return NAMED_ENTITIES[entity.toLowerCase()] ?? match;
    const hex = entity[1].toLowerCase() === 'x';
    const codePoint = Number.parseInt(entity.slice(hex ? 2 : 1), hex ? 16 : 10);
    try {
      return String.fromCodePoint(codePoint);
    } catch {
      return match;
    }
  });
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function decodeUri(value) {
  try {
    return decodeURI(value);
  } catch {
    return value;
  }
}

function encodeRepoPath(repoPath) {
  return repoPath.split('/').map(encodeURIComponent).join('/');
}

/** GitHub-style heading slug from plain text, used for in-document anchors. */
export function slugify(text) {
  return decodeEntities(String(text))
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, '')
    .replace(/\s/g, '-');
}

/** Plain heading text from marked inline tokens. Raw HTML and images add nothing. */
function headingText(tokens = []) {
  return tokens
    .map((token) => {
      if (token.type === 'html' || token.type === 'image') return '';
      if (token.tokens?.length) return headingText(token.tokens);
      return token.text ?? '';
    })
    .join('');
}

function lessonId(repoPath) {
  const name = repoPath
    .replace(/\/?README\.md$/i, '')
    .replace(/\.md$/i, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return `lesson-${name || 'readme'}`;
}

/**
 * Reads the parts and lessons of a Docsify sidebar in order. Plain list items
 * start a part; linked items are lessons. Translation paths, links outside the
 * repository, non-Markdown targets and duplicates are skipped without reading them.
 */
export function parseSidebar(markdown, sidebarPath, seen = new Set()) {
  const parts = [];
  const skipped = [];
  let current = null;
  for (const line of String(markdown).split(/\r?\n/)) {
    const item = /^\s*[-*+]\s+(.+?)\s*$/.exec(line);
    if (!item) continue;
    const link = /^\[([^\]]+)\]\(\s*<?([^)\s>]+)>?(?:\s+["'][^"']*["'])?\s*\)$/.exec(item[1]);
    if (!link) {
      current = { title: item[1].replace(/[*_`]/g, '').trim(), lessons: [] };
      parts.push(current);
      continue;
    }
    const [, title, target] = link;
    const external = /^([a-z][a-z0-9+.-]*:|\/\/)/i.test(target);
    const repoPath = external ? null : resolveRepoPath(sidebarPath, decodeUri(target.split('#')[0]));
    let reason = null;
    if (!repoPath || !/\.md$/i.test(repoPath)) reason = 'not a repository Markdown file';
    else if (isExcludedPath(repoPath)) reason = 'generated translation';
    else if (seen.has(repoPath)) reason = 'duplicate';
    if (reason) {
      skipped.push({ title, target, reason });
      continue;
    }
    seen.add(repoPath);
    if (!current) {
      current = { title: '', lessons: [] };
      parts.push(current);
    }
    current.lessons.push({ title, path: repoPath, id: lessonId(repoPath) });
  }
  return { parts: parts.filter((part) => part.lessons.length), skipped };
}

/**
 * Rewrites a link for the PDF. Included lessons become in-document anchors,
 * other repository files link to GitHub, and external web links are kept.
 * Returns null (render as plain text) for translations and unsafe targets.
 */
export function rewriteHref(raw, ctx) {
  const value = String(raw).trim();
  if (!value) return null;
  if (value.startsWith('#')) return `#${ctx.currentId}-${slugify(decodeUri(value.slice(1)))}`;
  if (value.startsWith('//')) return `https:${value}`;
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(value);
  if (scheme) return ['http', 'https', 'mailto'].includes(scheme[1].toLowerCase()) ? value : null;
  const hashIndex = value.indexOf('#');
  const fragment = hashIndex === -1 ? '' : value.slice(hashIndex + 1);
  const target = (hashIndex === -1 ? value : value.slice(0, hashIndex)).split('?')[0];
  const repoPath = resolveRepoPath(ctx.fromFile, decodeUri(target));
  if (repoPath === null || isExcludedPath(repoPath)) return null;
  const lesson = ctx.included.get(repoPath);
  if (lesson) return fragment ? `#${lesson}-${slugify(decodeUri(fragment))}` : `#${lesson}`;
  if (repoPath === '.') return REPO_URL;
  return `${SOURCE_URL}${encodeRepoPath(repoPath)}${fragment ? `#${fragment}` : ''}`;
}

/**
 * Maps a local English image to the export origin. Returns null for external,
 * translated, missing-extension or out-of-repository images, which are shown as alt text.
 */
export function rewriteImageSrc(raw, ctx) {
  const value = String(raw).trim();
  if (!value || /^([a-z][a-z0-9+.-]*:|\/\/)/i.test(value)) return null;
  const repoPath = resolveRepoPath(ctx.fromFile, decodeUri(value.split(/[?#]/)[0]));
  if (repoPath === null || isExcludedPath(repoPath)) return null;
  if (!IMAGE_TYPES[path.posix.extname(repoPath).toLowerCase()]) return null;
  return `${DOC_ORIGIN}${FILE_PREFIX}${encodeRepoPath(repoPath)}`;
}

function imagePlaceholder(alt) {
  const span = tree.createElement('span', htmlSpec.NS.HTML, [{ name: 'class', value: 'image-placeholder' }]);
  tree.insertText(span, `[Image${alt ? `: ${alt}` : ''}]`);
  return span;
}

function replaceNode(node, replacements) {
  const parent = node.parentNode;
  for (const item of replacements) {
    tree.detachNode(item);
    tree.insertBefore(parent, item, node);
  }
  tree.detachNode(node);
}

/** Removes active content from a parsed HTML tree and rewrites its links and images, in place. */
function sanitizeChildren(parent, ctx) {
  for (const node of [...parent.childNodes]) {
    if (tree.isTextNode(node)) continue;
    const name = node.tagName?.toLowerCase();
    if (!name || BLOCKED_TAGS.has(name)) {
      // Comments, document types and blocked elements are dropped with their content.
      tree.detachNode(node);
      continue;
    }
    sanitizeChildren(node, ctx);
    if (!SAFE_TAG_NAME.test(name)) {
      // A malformed element keeps its (already cleaned) content but not its tag.
      replaceNode(node, [...node.childNodes]);
      continue;
    }
    const attributes = node.attrs.filter(
      (attr) => SAFE_ATTRIBUTE_NAME.test(attr.name) && !attr.name.toLowerCase().startsWith('on'),
    );
    if (name === 'img') {
      const src = attributes.find((attr) => attr.name === 'src')?.value;
      const alt = attributes.find((attr) => attr.name === 'alt')?.value ?? '';
      const local = src ? rewriteImageSrc(src, ctx) : null;
      if (!local) {
        ctx.stats.imagePlaceholders += 1;
        replaceNode(node, [imagePlaceholder(alt)]);
        continue;
      }
      ctx.stats.localImages += 1;
      node.attrs = [{ name: 'src', value: local }, ...attributes.filter((attr) => !URL_ATTRIBUTES.has(attr.name))];
      continue;
    }
    node.attrs = attributes.filter((attr) => {
      if (!URL_ATTRIBUTES.has(attr.name)) return true;
      if (name !== 'a' || attr.name !== 'href') return false;
      const href = rewriteHref(attr.value, ctx);
      if (href === null) {
        ctx.stats.unlinked += 1;
        return false;
      }
      attr.value = href;
      return true;
    });
  }
}

/** Parses rendered lesson HTML, removes active content and rewrites links and images. */
export function rewriteHtml(html, ctx) {
  const fragment = parseFragment(String(html));
  sanitizeChildren(fragment, ctx);
  return serialize(fragment);
}

function renderLesson(markdown, ctx) {
  const used = new Map();
  const marked = new Marked({ gfm: true });
  marked.use({
    renderer: {
      // Lesson headings move down one level so each part title stays the top level.
      heading({ tokens, depth }) {
        const inner = this.parser.parseInline(tokens);
        let slug = slugify(headingText(tokens)) || 'section';
        const count = used.get(slug) ?? 0;
        used.set(slug, count + 1);
        if (count) slug += `-${count}`;
        const level = Math.min(depth + 1, 6);
        return `<h${level} id="${ctx.currentId}-${slug}">${inner}</h${level}>\n`;
      },
    },
  });
  return rewriteHtml(marked.parse(markdown), ctx);
}

/** Guarded reader: refuses translation paths before touching the file system. */
export function createReader(repoRoot = REPO_ROOT, readFile = readFileSync) {
  return (repoPath) => {
    if (isExcludedPath(repoPath)) throw new Error(`Refusing to read generated translation: ${repoPath}`);
    return readFile(path.join(repoRoot, ...toPosix(repoPath).split('/')), 'utf8');
  };
}

/**
 * Builds the export HTML from the sidebar(s). `read` receives repository-relative
 * paths and is only called for the sidebar and the English lessons it lists.
 */
export function buildDocument({ read, contents = CONFIG.contents }) {
  const parts = [];
  const skipped = [];
  const seen = new Set();
  for (const sidebarPath of contents) {
    if (isExcludedPath(sidebarPath)) throw new Error(`Sidebar is a generated translation: ${sidebarPath}`);
    const parsed = parseSidebar(read(sidebarPath), sidebarPath, seen);
    parts.push(...parsed.parts);
    skipped.push(...parsed.skipped);
  }
  const lessons = parts.flatMap((part) => part.lessons);
  if (!lessons.length) throw new Error(`No English lessons found in ${contents.join(', ')}`);

  const included = new Map(lessons.map((lesson) => [lesson.path, lesson.id]));
  const stats = { parts: parts.length, lessons: lessons.length, localImages: 0, imagePlaceholders: 0, unlinked: 0 };
  const toc = parts
    .map((part) => {
      const items = part.lessons
        .map((lesson) => `<li><a href="#${lesson.id}">${escapeHtml(lesson.title)}</a></li>`)
        .join('');
      const title = part.title ? `<span class="toc-part">${escapeHtml(part.title)}</span>` : '';
      return `<li>${title}<ol>${items}</ol></li>`;
    })
    .join('\n');
  const body = parts
    .map((part) =>
      part.lessons
        .map((lesson, index) => {
          const ctx = { fromFile: lesson.path, currentId: lesson.id, included, stats };
          const partTitle = index === 0 && part.title ? `<h1 class="part-title">${escapeHtml(part.title)}</h1>\n` : '';
          return `<section class="lesson" id="${lesson.id}">\n${partTitle}${renderLesson(read(lesson.path), ctx)}</section>`;
        })
        .join('\n'))
    .join('\n');

  const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${DOC_ORIGIN}; style-src 'unsafe-inline'">
<title>Machine Learning for Beginners</title>
<style>${STYLES}</style>
</head>
<body>
<header class="cover">
<h1>Machine Learning for Beginners</h1>
<p>A curriculum of ${lessons.length} lessons</p>
<p><a href="${REPO_URL}">${REPO_URL}</a></p>
</header>
<nav class="toc" aria-labelledby="contents">
<h1 id="contents">Contents</h1>
<ol>
${toc}
</ol>
</nav>
${body}
</body>
</html>
`;
  return { html, parts, lessons, skipped, stats };
}

function isFile(filePath) {
  try {
    return statSync(filePath).isFile();
  } catch {
    return false;
  }
}

/**
 * Decides how the browser request for `url` is answered. Only the export page
 * and English images inside the repository are served; everything else is blocked
 * before any file system access.
 */
export function resolveRequest(url, { repoRoot = REPO_ROOT, fileExists = isFile } = {}) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return { action: 'block', reason: 'invalid URL' };
  }
  if (parsed.origin !== DOC_ORIGIN) return { action: 'block', reason: 'outside the export page' };
  if (parsed.pathname === '/index.html') return { action: 'document' };
  if (!parsed.pathname.startsWith(FILE_PREFIX)) return { action: 'block', reason: 'unknown path' };
  let requested;
  try {
    requested = decodeURIComponent(parsed.pathname.slice(FILE_PREFIX.length));
  } catch {
    return { action: 'block', reason: 'invalid path encoding' };
  }
  const repoPath = resolveRepoPath('', requested);
  if (repoPath === null) return { action: 'block', reason: 'outside the repository' };
  if (isExcludedPath(repoPath)) return { action: 'block', reason: 'generated translation' };
  const contentType = IMAGE_TYPES[path.posix.extname(repoPath).toLowerCase()];
  if (!contentType) return { action: 'block', reason: 'not an image' };
  const filePath = path.join(repoRoot, ...repoPath.split('/'));
  const relative = path.relative(repoRoot, filePath);
  if (!relative || relative.startsWith('..') || path.isAbsolute(relative)) {
    return { action: 'block', reason: 'outside the repository' };
  }
  if (!fileExists(filePath)) return { action: 'missing', repoPath };
  return { action: 'file', path: filePath, contentType, repoPath };
}

async function launchBrowser(chromium, env = process.env) {
  const attempts = env.PDF_BROWSER_PATH
    ? [['PDF_BROWSER_PATH', { executablePath: env.PDF_BROWSER_PATH }]]
    : [['Google Chrome', { channel: 'chrome' }], ['Microsoft Edge', { channel: 'msedge' }], ['Playwright Chromium', {}]];
  const failures = [];
  for (const [label, options] of attempts) {
    try {
      return { browser: await chromium.launch({ headless: true, ...options }), label };
    } catch (error) {
      failures.push(`${label}: ${String(error.message).split('\n')[0]}`);
    }
  }
  throw new Error(
    'No supported browser was found. Install Google Chrome or Microsoft Edge, or set '
    + 'PDF_BROWSER_PATH to a Chromium-based browser executable.\n'
    + failures.join('\n'),
  );
}

export async function exportPdf({ repoRoot = REPO_ROOT, log = console.log } = {}) {
  const { chromium } = await import('playwright-core');
  const exportPage = buildDocument({ read: createReader(repoRoot) });
  for (const item of exportPage.skipped) log(`Skipped sidebar entry "${item.title}" (${item.reason})`);

  const blocked = [];
  const missing = [];
  const served = [];
  const { browser, label } = await launchBrowser(chromium);
  try {
    const context = await browser.newContext({
      viewport: CONFIG.viewport,
      serviceWorkers: 'block',
      javaScriptEnabled: false,
    });
    await context.route('**/*', async (route) => {
      const url = route.request().url();
      const decision = resolveRequest(url, { repoRoot });
      if (decision.action === 'document') {
        return route.fulfill({ status: 200, contentType: 'text/html; charset=utf-8', body: exportPage.html });
      }
      if (decision.action === 'file') {
        served.push(decision.repoPath);
        return route.fulfill({ status: 200, contentType: decision.contentType, path: decision.path });
      }
      if (decision.action === 'missing') {
        missing.push(decision.repoPath);
        return route.fulfill({ status: 404, body: '' });
      }
      blocked.push(`${url} (${decision.reason})`);
      return route.abort('blockedbyclient');
    });
    const page = await context.newPage();
    await page.goto(DOC_URL, { waitUntil: 'load', timeout: 180_000 });
    await page.evaluate(async () => {
      await document.fonts.ready;
    });
    await page.emulateMedia({ media: CONFIG.emulateMedia });
    const broken = await page.$$eval('img', (images) =>
      images.filter((image) => !image.complete || image.naturalWidth === 0).map((image) => image.getAttribute('src')));
    const pdf = await page.pdf({ ...CONFIG.pdfOptions, outline: true, tagged: true });

    const output = path.join(repoRoot, ...CONFIG.output.split('/'));
    mkdirSync(path.dirname(output), { recursive: true });
    writeFileSync(output, pdf);

    const { stats } = exportPage;
    log(`Rendered with ${label} ${browser.version()}.`);
    log(`Exported ${stats.lessons} English lessons in ${stats.parts} parts to ${CONFIG.output} (${pdf.length} bytes).`);
    log(`Local images: ${stats.localImages}. Images shown as alt text (external or excluded): ${stats.imagePlaceholders}. `
      + `Links shown as text (translations or unsafe targets): ${stats.unlinked}.`);
    log(`Blocked requests: ${blocked.length}. Missing images: ${missing.length}. Images that failed to load: ${broken.length}.`);
    for (const item of [...blocked, ...missing, ...broken]) log(`  ${item}`);
    return { output, bytes: pdf.length, stats, served, blocked, missing, broken };
  } finally {
    await browser.close();
  }
}

const invokedDirectly = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invokedDirectly) {
  exportPdf().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
