'use strict';

const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '..', '..');
const lessons = [
  ['2-Regression/1-Tools/solution/R/lesson_1.html', 'e', true],
  ['2-Regression/2-Data/solution/R/lesson_2.html', 'e', true],
  ['2-Regression/4-Logistic/solution/R/lesson_4.html', 't', false],
  ['4-Classification/2-Classifiers-1/solution/R/lesson_11.html', 't', false],
  ['4-Classification/3-Classifiers-2/solution/R/lesson_12.html', 't', false],
];

// Exact Bootstrap 3.3.5 embedded by the checked-in R Markdown outputs.
const bootstrapHash = '4a4de7903ea62d330e17410ea4db6c22bcbeb350ac6aa402d6b54b4c0cbed327';
const bootstrapChanges = [
  ['var g=a(f);b&&b.preventDefault()', 'var g=a(document).find(f);b&&b.preventDefault()'],
  [String.raw`f=a(e.attr("data-target")||(d=e.attr("href"))&&d.replace(/.*(?=#[^\s]+$)/,""))`,
    String.raw`f=a(document).find(e.attr("data-target")||(d=e.attr("href"))&&d.replace(/.*(?=#[^\s]+$)/,""))`],
  ['return a(d)}function c(b)', 'return a(document).find(d)}function c(b)'],
  ['var d=c&&a(c);return d&&d.length?d:b.parent()',
    'var d=c&&a(document).find(c);return d&&d.length?d:b.parent()'],
  [String.raw`f=a(d.attr("data-target")||e&&e.replace(/.*(?=#[^\s]+$)/,""))`,
    String.raw`f=a(document).find(d.attr("data-target")||e&&e.replace(/.*(?=#[^\s]+$)/,""))`],
  ['var h=a(d);this.activate(b.closest("li"),c)',
    'var h="string"==typeof d?a(document).find(d):a(d);this.activate(b.closest("li"),c)'],
  ['a.find(".tooltip-inner")[this.options.html?"html":"text"](b)',
    'a.find(".tooltip-inner").text(b)'],
  ['a.find(".popover-title")[this.options.html?"html":"text"](b)',
    'a.find(".popover-title").text(b)'],
  ['a.find(".popover-content").children().detach().end()[this.options.html?"string"==typeof c?"html":"append":"text"](c)',
    'a.find(".popover-content").children().detach().end().text(c)'],
  ['this.options.viewport&&a(a.isFunction(this.options.viewport)?this.options.viewport.call(this,this.$element):this.options.viewport.selector||this.options.viewport)',
    'this.options.viewport&&function(b){return"string"==typeof b?a(document).find(b):a(b)}(a.isFunction(this.options.viewport)?this.options.viewport.call(this,this.$element):this.options.viewport.selector||this.options.viewport)'],
  ['this.$target=a(this.options.target).on("scroll.bs.affix.data-api"',
    'this.$target=("string"==typeof this.options.target?a(document).find(this.options.target):a(this.options.target)).on("scroll.bs.affix.data-api"'],
];

function count(text, part) {
  return text.split(part).length - 1;
}

function replaceExactly(text, before, after, label) {
  const oldCount = count(text, before);
  const newCount = count(text, after);
  if (oldCount === 1 && newCount === 0) return text.replace(before, () => after);
  if (oldCount === 0 && newCount === 1) return text;
  throw new Error(`Unexpected ${label}: expected exactly one original or hardened occurrence`);
}

function changesFor(variable, radio) {
  const changes = [...bootstrapChanges];
  const punctuation = String.raw`/[!"$%&'()*+,.\/:;<=>?@\[\]\^` + '`' + String.raw`{|}~]/g,"\\$&"`;
  changes.push([
    `_sanitizeSelector:function(${variable}){return ${variable}?${variable}.replace(${punctuation}):""}`,
    `_sanitizeSelector:function(${variable}){return ${variable}?${variable}.replace(/\\\\/g,"\\\\\\\\").replace(${punctuation}):""}`,
  ]);
  if (radio) {
    changes.push([
      '_=e(n.of),x=e.position.getWithinInfo(n.within)',
      '_="string"==typeof n.of?e(document).find(n.of):e(n.of),x=e.position.getWithinInfo(n.within)',
    ], [
      'getWithinInfo:function(t){var i=e(t||window)',
      'getWithinInfo:function(t){var i="string"==typeof t?e(document).find(t):e(t||window)',
    ], [
      'isDocument:n,offset:i.offset()||{left:0,top:0}',
      'isDocument:n,offset:s||n?{left:0,top:0}:i.offset()||{left:0,top:0}',
    ]);
    changes.push([
      String.raw`i=i.replace(/'/g,"\\'"),n=s?e(s).find("[name='"+i+"'][type=radio]"):e("[name='"+i+"'][type=radio]",t.ownerDocument).filter(function(){return!this.form})`,
      String.raw`n=e(s||t.ownerDocument).find("input[type=radio]").filter(function(){return this.name===i&&(s||!this.form)})`,
    ]);
  } else {
    changes.push([
      'getWithinInfo:function(t){var e=V(t||window)',
      'getWithinInfo:function(t){var e="string"==typeof t?V(document).find(t):V(t||window)',
    ], [
      'offset:!i&&!s?V(t).offset():{left:0,top:0}',
      'offset:!i&&!s?e.offset():{left:0,top:0}',
    ]);
  }
  return changes;
}

function hardenHtml(html, variable, radio) {
  const bundles = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script\b[^>]*>/gi)]
    .map((match) => match[1]).filter((script) => script.includes('Bootstrap v3.3.5'));
  if (bundles.length !== 1) throw new Error('Expected exactly one Bootstrap 3.3.5 bundle');
  // Recognize a previously hardened bundle by reversing only our exact changes.
  let original = bundles[0];
  for (const [before, after] of bootstrapChanges) {
    original = replaceExactly(original, after, before, 'Bootstrap patch');
  }
  if (createHash('sha256').update(original.replace(/\r\n/g, '\n')).digest('hex') !== bootstrapHash) {
    throw new Error('Unexpected Bootstrap bundle; review the new vendor version before hardening');
  }
  for (const [before, after] of changesFor(variable, radio)) {
    html = replaceExactly(html, before, after, 'vendor patch');
  }
  return html;
}

function main(args) {
  if (args.some((arg) => arg !== '--check') || args.length > 1) {
    throw new Error('Usage: node .github\\scripts\\harden-r-html.cjs [--check]');
  }
  // Validate every input before writing any file.
  const outputs = lessons.map(([relative, variable, radio]) => {
    const file = path.join(root, ...relative.split('/'));
    const before = fs.readFileSync(file, 'utf8');
    return { file, relative, before, after: hardenHtml(before, variable, radio) };
  });
  const changed = outputs.filter(({ before, after }) => before !== after);
  if (args.includes('--check') && changed.length) {
    throw new Error(`Hardening required: ${changed.map(({ relative }) => relative).join(', ')}`);
  }
  for (const { file, after } of changed) fs.writeFileSync(file, after);
  console.log(`Verified ${outputs.length} R HTML lessons; hardened ${changed.length}.`);
}

module.exports = { hardenHtml, lessons };
if (require.main === module) {
  try {
    main(process.argv.slice(2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
