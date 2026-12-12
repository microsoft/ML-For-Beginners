import assert from 'node:assert/strict';
import path from 'node:path';
import test from 'node:test';

import { parseFragment } from 'parse5';

import {
  DOC_ORIGIN,
  buildDocument,
  createReader,
  parseSidebar,
  resolveRequest,
  rewriteHtml,
} from '../../export-pdf.mjs';

// In-memory English sources only. Translation paths appear as strings so the
// tests can prove they are never read, linked or requested.
const sidebar = [
  '- Introduction',
  '  - [Intro](../1-Introduction/1-intro-to-ML/README.md)',
  '  - [French copy](../translations/fr/1-Introduction/1-intro-to-ML/README.md)',
  '  - [Intro again](../1-Introduction/1-intro-to-ML/README.md)',
  '',
  '- Regression',
  '  - [Tools](../2-Regression/1-Tools/README.md)',
  '  - [Website](https://example.com/page.md)',
  '  - [Nested copy](../2-Regression/Translated_Images/notes.md)',
].join('\n');

const sources = {
  'docs/_sidebar.md': sidebar,
  '1-Introduction/1-intro-to-ML/README.md': [
    '# Intro',
    '## Get started',
    'Read [Tools](../../2-Regression/1-Tools/README.md#install-python) and [this section](#get-started).',
    'See the [data](../data/sample.csv), the [French lesson](../../translations/fr/README.md), '
      + '[Docsify](https://docsify.js.org) and [a script link](javascript:alert(1)).',
    '![Sketchnote](../../sketchnotes/ml.png)',
    '![Translated sketchnote](../../translated_images/ml.fr.png)',
    '[![Video](https://img.youtube.com/vi/x/0.jpg)](https://youtu.be/x)',
    '<img src="images/diagram.png" alt="Diagram" onerror="alert(1)">',
    '<script>alert(1)</script>',
    '```html\n<script src="https://cdn.example.com/x.js"></script>\n```',
  ].join('\n\n'),
  '2-Regression/1-Tools/README.md': '# Tools\n\n## Install Python\n\n[Back](../../1-Introduction/1-intro-to-ML/README.md)',
};

test('the sidebar keeps English lesson order and skips translations, duplicates and web pages', () => {
  const { parts, skipped } = parseSidebar(sidebar, 'docs/_sidebar.md');

  assert.deepEqual(parts.map((part) => part.title), ['Introduction', 'Regression']);
  assert.deepEqual(
    parts.flatMap((part) => part.lessons.map((lesson) => lesson.path)),
    ['1-Introduction/1-intro-to-ML/README.md', '2-Regression/1-Tools/README.md'],
  );
  assert.deepEqual(
    skipped.map((item) => [item.title, item.reason]),
    [
      ['French copy', 'generated translation'],
      ['Intro again', 'duplicate'],
      ['Website', 'not a repository Markdown file'],
      ['Nested copy', 'generated translation'],
    ],
  );
});

test('the export page reads only English sources and rewrites links and images', () => {
  const reads = [];
  const { html, stats } = buildDocument({
    read: (repoPath) => {
      reads.push(repoPath);
      return sources[repoPath];
    },
  });

  assert.deepEqual(reads, [
    'docs/_sidebar.md',
    '1-Introduction/1-intro-to-ML/README.md',
    '2-Regression/1-Tools/README.md',
  ]);
  assert.ok(html.indexOf('id="lesson-1-introduction-1-intro-to-ml"') < html.indexOf('id="lesson-2-regression-1-tools"'));
  assert.match(html, /<a href="#lesson-1-introduction-1-intro-to-ml">Intro<\/a>.*<a href="#lesson-2-regression-1-tools">Tools<\/a>/s);

  // Links between included lessons and headings become in-document anchors.
  assert.match(html, /id="lesson-2-regression-1-tools-install-python"/);
  assert.match(html, /href="#lesson-2-regression-1-tools-install-python"/);
  assert.match(html, /href="#lesson-1-introduction-1-intro-to-ml-get-started"/);
  assert.match(html, /href="#lesson-1-introduction-1-intro-to-ml">Back</);
  // Other repository files link to GitHub; web links stay; translation and script links become text.
  assert.match(html, /href="https:\/\/github\.com\/microsoft\/ML-For-Beginners\/blob\/main\/1-Introduction\/data\/sample\.csv"/);
  assert.match(html, /href="https:\/\/docsify\.js\.org"/);
  assert.match(html, /<a>French lesson<\/a>/);
  assert.match(html, /<a>a script link<\/a>/);

  // Local English images load from the export origin; others keep their alt text.
  assert.match(html, new RegExp(`<img src="${DOC_ORIGIN}/files/sketchnotes/ml\\.png" alt="Sketchnote"`));
  assert.match(html, new RegExp(`<img src="${DOC_ORIGIN}/files/1-Introduction/1-intro-to-ML/images/diagram\\.png" alt="Diagram">`));
  assert.match(html, /\[Image: Translated sketchnote\]/);
  assert.match(html, /<a href="https:\/\/youtu\.be\/x"><span class="image-placeholder">\[Image: Video\]<\/span><\/a>/);

  // Code keeps its formatting, and active content is removed.
  assert.match(html, /<pre><code class="language-html">&lt;script src="https:\/\/cdn\.example\.com\/x\.js"&gt;&lt;\/script&gt;/);
  assert.doesNotMatch(html, /<script|onerror|javascript:|translations\/|translated_images\//i);

  assert.deepEqual(stats, { parts: 2, lessons: 2, localImages: 2, imagePlaceholders: 2, unlinked: 2 });
});

test('lesson HTML is parsed, so split, nested or commented-out active content cannot survive', () => {
  const stats = { localImages: 0, imagePlaceholders: 0, unlinked: 0 };
  const ctx = { fromFile: '1-Introduction/README.md', currentId: 'lesson-x', included: new Map(), stats };
  const tricky = [
    '<scr<script>ipt>alert(1)</script>',
    '<<script>script>alert(2)</script>',
    '<!--<script>alert(3)</script>-->',
    '<!-- closed with an exclamation mark --!><script>alert(4)</script>',
    '<p title="<script>" onclick="alert(5)" data-<x="y">Keep this text</p>',
    '<svg><script>alert(6)</script><a xlink:href="javascript:alert(7)">SVG link</a></svg>',
    '<a href="java&#115;cript:alert(8)">Encoded link</a>',
    '<template><script>alert(9)</script></template><iframe src="https://example.com"></iframe>',
    '<style>body { display: none }</style><noscript><img src=x onerror=alert(10)></noscript>',
    '<!-- unterminated <script>alert(11)</script>',
  ].join('\n');

  const output = rewriteHtml(tricky, ctx);

  const elements = [];
  const attributes = [];
  let comments = 0;
  const walk = (node) => {
    for (const child of node.childNodes ?? []) {
      if (child.nodeName === '#comment') comments += 1;
      if (child.tagName) {
        elements.push(child.tagName);
        attributes.push(...child.attrs.map((attr) => `${attr.name}=${attr.value}`));
      }
      walk(child);
    }
  };
  walk(parseFragment(output));

  assert.doesNotMatch(output, /<script|<!--|onclick|onerror|javascript:/i);
  assert.equal(comments, 0);
  assert.deepEqual([...new Set(elements)].sort(), ['a', 'p', 'svg']);
  assert.deepEqual(attributes, ['title=<script>']);
  for (const text of ['Keep this text', 'SVG link', 'Encoded link']) assert.ok(output.includes(text), text);
  assert.deepEqual(stats, { localImages: 0, imagePlaceholders: 0, unlinked: 2 });
  // Cleaning the output again changes nothing: it re-parses to the same safe tree.
  assert.equal(rewriteHtml(output, { ...ctx, stats: { localImages: 0, imagePlaceholders: 0, unlinked: 0 } }), output);
});

test('heading anchors come from the heading text, not its HTML', () => {
  const lesson = [
    '# Lesson',
    '## Use `<script>` tags & <span class="note">HTML</span>',
    '## <a name="setup"></a>Set up ![icon](images/icon.png)',
    '## Set up',
    '[Jump](#use-script-tags--html)',
  ].join('\n\n');
  const files = { 'docs/_sidebar.md': '- Part\n  - [Lesson](../lesson/README.md)', 'lesson/README.md': lesson };
  const { html } = buildDocument({ read: (repoPath) => files[repoPath] });

  const ids = [...html.matchAll(/<h\d id="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(ids, [
    'contents',
    'lesson-lesson-lesson',
    'lesson-lesson-use-script-tags--html',
    'lesson-lesson-set-up',
    'lesson-lesson-set-up-1',
  ]);
  assert.match(html, /<a href="#lesson-lesson-use-script-tags--html">Jump<\/a>/);
});

test('the file reader refuses translation paths before touching the file system', () => {
  const touched = [];
  const read = createReader(path.resolve('/repo'), (filePath) => {
    touched.push(filePath);
    return '';
  });

  assert.throws(() => read('translations/fr/README.md'), /generated translation/);
  assert.throws(() => read('quiz-app/src/assets/translations/fr.json'), /generated translation/);
  assert.throws(() => read('6-NLP/Translated_Images/notes.md'), /generated translation/);
  assert.equal(touched.length, 0);

  read('docs/_sidebar.md');
  assert.deepEqual(touched, [path.join(path.resolve('/repo'), 'docs', '_sidebar.md')]);
});

test('the browser can load only the export page and English images inside the repository', () => {
  const repoRoot = path.resolve('/repo');
  const checked = [];
  const ask = (url) => resolveRequest(url, {
    repoRoot,
    fileExists: (filePath) => {
      checked.push(filePath);
      return true;
    },
  });

  assert.equal(ask(`${DOC_ORIGIN}/index.html`).action, 'document');
  assert.deepEqual(ask(`${DOC_ORIGIN}/files/sketchnotes/ml%20notes.png`), {
    action: 'file',
    path: path.join(repoRoot, 'sketchnotes', 'ml notes.png'),
    contentType: 'image/png',
    repoPath: 'sketchnotes/ml notes.png',
  });

  for (const url of [
    `${DOC_ORIGIN}/files/translations/fr/images/a.png`,
    `${DOC_ORIGIN}/files/translated_images/a.png`,
    `${DOC_ORIGIN}/files/quiz-app/src/assets/Translations/a.png`,
    `${DOC_ORIGIN}/files/images/%2e%2e/translations/a.png`,
    `${DOC_ORIGIN}/files/images%5ctranslated_images%5ca.png`,
    `${DOC_ORIGIN}/files/images%2f..%2f..%2fsecret.png`,
    `${DOC_ORIGIN}/files/README.md`,
    `${DOC_ORIGIN}/other/a.png`,
    'https://img.youtube.com/vi/x/0.jpg',
    'file:///repo/sketchnotes/ml.png',
  ]) {
    assert.equal(ask(url).action, 'block', url);
  }
  assert.deepEqual(checked, [path.join(repoRoot, 'sketchnotes', 'ml notes.png')]);
});
