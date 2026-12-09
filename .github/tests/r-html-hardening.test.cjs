'use strict';

const assert = require('node:assert/strict');
const { execFileSync, spawn, spawnSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { pathToFileURL } = require('node:url');
const { setTimeout: delay } = require('node:timers/promises');
const { hardenHtml, lessons } = require('../scripts/harden-r-html.cjs');

const root = path.resolve(__dirname, '..', '..');
const browser = [
  process.env.R_HTML_BROWSER,
  path.join(process.env['PROGRAMFILES(X86)'] || 'C:\\Program Files (x86)', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
  path.join(process.env.PROGRAMFILES || 'C:\\Program Files', 'Google', 'Chrome', 'Application', 'chrome.exe'),
].find((file) => file && fs.existsSync(file));

function scripts(html) {
  return [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script\b[^>]*>/gi)]
    .filter((match) => !/\btype=["']application\/json["']/.test(match[1]))
    .map((match) => match[2]).filter((script) => script.trim());
}

function withoutPatchedBundles(html) {
  return html.replace(/<script\b[^>]*>[\s\S]*?<\/script\b[^>]*>/gi, (tag) =>
    /Bootstrap v3\.3\.5|jQuery UI -/.test(tag) ? '<script>VENDOR</script>' : tag);
}

// This function runs inside Chromium, against the actual scripts extracted from each lesson.
function browserChecks(hasLegacyRadio, source, filename) {
  const failures = [];
  let passed = 0;
  const $ = window.jQuery;
  function check(name, run) {
    try { run(); passed++; } catch (error) { failures.push(name + ': ' + error.message); }
  }
  function equal(actual, expected) {
    if (actual !== expected) throw new Error('Expected ' + String(expected) + ', got ' + String(actual));
  }
  function fixture(markup) {
    $('#fixture').remove();
    return $('<div id="fixture"></div>').html(markup).appendTo(document.body);
  }
  function rejectsHtmlLookup(run, payload) {
    let lookups = 0;
    let constructions = 0;
    const find = $.fn.find;
    const init = $.fn.init;
    $.fn.find = function (selector) {
      if (selector === payload && this[0] === document) lookups++;
      return find.apply(this, arguments);
    };
    $.fn.init = function (selector, context, root) {
      if (selector === payload) constructions++;
      return new init(selector, context, root);
    };
    $.fn.init.prototype = init.prototype;
    try {
      let rejected = false;
      try { run(); } catch (error) {
        if (!/Syntax error|unrecognized expression/.test(error.message)) throw error;
        rejected = true;
      }
      equal(lookups, 1);
      equal(constructions, 0);
      equal(rejected, true);
    } finally {
      $.fn.find = find;
      $.fn.init = init;
    }
  }
  const payload = '<img src=x onerror="window.__rHtmlInjected=1">';
  window.__rHtmlInjected = 0;
  $.support.transition = false;

  check('UI selectors round-trip literal quotes, backslashes and punctuation', () => {
    const sanitize = $.ui.tabs.prototype._sanitizeSelector.bind($.ui.tabs.prototype);
    for (const suffix of ['plain', '\\', '\\\\', '\\"', "\\'", '\\]', "\\'][id]", '!"$%&\'()*+,.\/:;<=>?@[]^`{|}~', 'café']) {
      const element = document.createElement('div');
      element.id = 'panel-' + suffix;
      document.body.appendChild(element);
      equal($(document).find(sanitize('#' + element.id))[0], element);
      element.remove();
    }
    equal(sanitize(''), '');
  });

  if (hasLegacyRadio) check('legacy UI radio grouping uses literal names and keeps form boundaries', () => {
    const f = fixture('<form id="form-a"></form><form id="form-b"></form>');
    let serial = 0;
    function radio(name, form, checked) {
      const id = 'radio-' + (++serial);
      const input = $('<input type="radio">').attr({ id, name }).prop('checked', checked).appendTo(form || f);
      $('<label></label>').attr('for', id).text(id).appendTo(form || f);
      input.button();
      return input;
    }
    for (const name of ["name\\'[]", 'name\\"#,:', "x'][type=radio], input[name='other"]) {
      for (const form of [f.find('#form-a'), null]) {
        const selected = radio(name, form, true);
        const peer = radio(name, form, false);
        const differentName = radio('other', form, false);
        const differentForm = radio(name, f.find('#form-b'), false);
        const associated = radio(name, null, false).attr('form', 'form-b');
        for (const input of [peer, differentName, differentForm, associated]) input.button('widget').addClass('ui-state-active');
        selected.button('refresh');
        equal(selected.button('widget').hasClass('ui-state-active'), true);
        equal(peer.button('widget').hasClass('ui-state-active'), false);
        for (const input of [differentName, differentForm, associated]) {
          equal(input.button('widget').hasClass('ui-state-active'), true);
        }
      }
    }
  });

  for (const kind of ['alert', 'carousel', 'collapse', 'dropdown', 'modal', 'tab']) {
    check(kind + ' treats DOM targets as selectors, never HTML', () => {
      for (const attribute of ['data-target', 'href']) {
        const toggle = kind === 'alert' ? 'data-dismiss="alert"' :
          kind === 'carousel' ? 'data-slide="next"' : 'data-toggle="' + kind + '"';
        const f = fixture('<ul><li><a ' + toggle + '>toggle</a></li></ul>');
        const link = f.find('a').attr(attribute, payload);
        let lookups = 0;
        const find = $.fn.find;
        $.fn.find = function (selector) {
          if (selector === payload && this[0] === document) lookups++;
          return find.apply(this, arguments);
        };
        try {
          try { link.trigger('click'); } catch (error) {
            if (!/Syntax error|unrecognized expression/.test(error.message)) throw error;
          }
        } finally { $.fn.find = find; }
        // Dropdown intentionally ignores hrefs without an alphabetic fragment.
        equal(lookups, kind === 'dropdown' && attribute === 'href' ? 0 : 1);
        equal(f.find('img').length, 0);
        equal(window.__rHtmlInjected, 0);
      }
    });
  }

  check('normal Bootstrap target lookups and navigation still work', () => {
    let f = fixture('<div id="notice" class="alert in"><a data-dismiss="alert" href="#notice">close</a></div>');
    f.find('a').trigger('click');
    equal(f.find('#notice').length, 0);

    f = fixture('<div id="slides" class="carousel"><div class="carousel-inner"><div class="item active"></div><div class="item"></div></div></div><a data-slide="next" href="#slides">next</a>');
    f.find('.carousel').carousel({ interval: false });
    f.find('a').trigger('click');
    equal(f.find('.item').last().hasClass('active'), true);

    f = fixture('<div id="fold" class="collapse"></div><a data-toggle="collapse" href="#fold">fold</a>');
    f.find('a').trigger('click');
    equal(f.find('#fold').hasClass('in'), true);

    f = fixture('<div id="menu" class="dropdown"><a data-toggle="dropdown" data-target="#menu">menu</a></div>');
    f.find('a').trigger('click');
    equal(f.find('#menu').hasClass('open'), true);

    f = fixture('<div id="dialog" class="modal" tabindex="-1"><div class="modal-dialog"><div class="modal-content">dialog</div></div></div><a data-toggle="modal" href="#dialog" data-backdrop="false">open</a>');
    f.find('a').trigger('click');
    equal(f.find('#dialog').hasClass('in'), true);
    f.find('#dialog').modal('hide');

    f = fixture('<ul class="nav"><li class="active"><a href="#old">old</a></li><li><a data-toggle="tab" href="#new">new</a></li></ul><div><div id="old" class="active"></div><div id="new"></div></div>');
    f.find('[data-toggle="tab"]').trigger('click');
    equal(f.find('#new').hasClass('active'), true);
    f.find('a').first().attr('data-toggle', 'tab').data('target', f.find('#old')[0]).trigger('click');
    equal(f.find('#old').hasClass('active'), true);
  });

  check('tooltip and popover content remains text even with html:true', () => {
    for (const html of [false, true]) {
      const f = fixture('<a id="tip">tip</a><a id="pop">popover</a>');
      const tipElement = f.find('#tip').attr('data-original-title', payload);
      window.bootstrapTooltip.call(tipElement, { html });
      const tip = tipElement.data('bs.tooltip');
      tip.setContent();
      equal(tip.tip().find('.tooltip-inner').text(), payload);
      equal(tip.tip().find('.tooltip-inner').children().length, 0);
      const pop = f.find('#pop').attr({ 'data-original-title': payload, 'data-content': payload })
        .popover({ html }).data('bs.popover');
      pop.setContent();
      for (const selector of ['.popover-title', '.popover-content']) {
        equal(pop.tip().find(selector).text(), payload);
        equal(pop.tip().find(selector).children().length, 0);
      }
      equal(tip.tip().hasClass('tooltip'), true);
      equal(pop.tip().hasClass('popover'), true);
    }
    const f = fixture('<a id="callback-tip" data-html="true">tip</a><a id="callback-pop" data-html="true">popover</a>');
    window.bootstrapTooltip.call(f.find('#callback-tip'), { title: () => payload });
    const tip = f.find('#callback-tip').data('bs.tooltip');
    equal(tip.options.html, true);
    tip.setContent();
    equal(tip.tip().find('.tooltip-inner').text(), payload);
    const pop = f.find('#callback-pop').popover({ title: () => payload, content: () => payload }).data('bs.popover');
    equal(pop.options.html, true);
    pop.setContent();
    equal(pop.tip().find('.popover-content').text(), payload);
    equal(pop.tip().find('.popover-content').children().length, 0);
  });

  check('tooltip and popover viewport strings cannot construct HTML', () => {
    for (const kind of ['tooltip', 'popover']) {
      for (const viewport of [payload, { selector: payload }, () => payload]) {
        const element = fixture('<a>tip</a>').find('a');
        rejectsHtmlLookup(() => {
          if (kind === 'tooltip') window.bootstrapTooltip.call(element, { viewport });
          else element.popover({ viewport });
        }, payload);
      }
    }
  });

  check('tooltip viewports preserve selectors, objects, callbacks and disabled options', () => {
    const f = fixture('<div id="viewport"></div><a>tip</a>');
    const target = f.find('#viewport')[0];
    for (const [viewport, expected] of [
      ['#viewport', target],
      [{ selector: '#viewport', padding: 4 }, target],
      [target, target],
      [$(target), target],
      [window, window],
      [document, document],
      [undefined, document.body],
    ]) {
      const element = $('<a>tip</a>').appendTo(f);
      const options = viewport === undefined ? {} : { viewport };
      window.bootstrapTooltip.call(element, options);
      equal(element.data('bs.tooltip').$viewport[0], expected);
    }
    for (const result of ['#viewport', target, $(target)]) {
      const element = $('<a>callback</a>').appendTo(f);
      let calls = 0;
      window.bootstrapTooltip.call(element, {
        viewport: function (argument) {
          calls++;
          equal(this.$element[0], element[0]);
          equal(argument[0], element[0]);
          return result;
        },
      });
      equal(calls, 1);
      equal(element.data('bs.tooltip').$viewport[0], target);
    }
    const element = $('<a>disabled</a>').appendTo(f);
    window.bootstrapTooltip.call(element, { viewport: false });
    equal(element.data('bs.tooltip').$viewport, false);
  });

  check('affix target strings cannot construct HTML', () => {
    const element = fixture('<div>affix</div>').find('div');
    rejectsHtmlLookup(() => element.affix({ target: payload }), payload);
  });

  check('affix targets preserve selectors, elements, jQuery objects and the default window', () => {
    const f = fixture('<div id="scroll-target"></div>');
    const target = f.find('#scroll-target')[0];
    for (const [option, expected] of [
      ['#scroll-target', target], [target, target], [$(target), target], [window, window],
    ]) {
      const element = $('<div>affix</div>').appendTo(f).affix({ target: option });
      equal(element.data('bs.affix').$target[0], expected);
    }
    const element = $('<div>default</div>').appendTo(f).affix();
    equal(element.data('bs.affix').$target[0], window);
  });

  check('position target and containment strings cannot construct HTML', () => {
    const f = fixture('<div id="position-target"></div><div id="positioned"></div>');
    rejectsHtmlLookup(() => f.find('#positioned').position({ of: payload }), payload);
    rejectsHtmlLookup(() => f.find('#positioned').position({ of: '#position-target', within: payload }), payload);
  });

  check('positioning preserves selector, element, jQuery, window, document and event targets', () => {
    const f = fixture('<div id="position-target" style="position:absolute;left:40px;top:60px;width:80px;height:30px"></div><div id="positioned" style="position:absolute;width:10px;height:10px"></div>');
    const target = f.find('#position-target')[0];
    const element = f.find('#positioned');
    for (const of of ['#position-target', target, $(target), window, document,
      $.Event('click', { pageX: 45, pageY: 65 })]) {
      let positioned = 0;
      element.position({
        of, my: 'left top', at: 'left top', collision: 'none',
        using: function (properties) {
          positioned++;
          equal(Number.isFinite(properties.left), true);
          equal(Number.isFinite(properties.top), true);
        },
      });
      equal(positioned, 1);
    }
    const expected = $(target).offset();
    for (const [within, container] of [
      ['#position-target', target], [target, target], [$(target), target],
      [window, window], [document, document], [undefined, window],
    ]) {
      const info = $.position.getWithinInfo(within);
      equal(info.element[0], container);
      let positioned = 0;
      element.position({
        of: '#position-target', within, my: 'left top', at: 'left top', collision: 'none',
        using: function (properties) {
          positioned++;
          equal(properties.left, expected.left);
          equal(properties.top, expected.top);
        },
      });
      equal(positioned, 1);
    }
  });

  check('floating table of contents still builds navigation', () => {
    const f = fixture('<div id="TOC"></div><div id="lesson-content"><h1 id="intro">Introduction</h1><h2 id="details">Details</h2></div>');
    f.find('#TOC').tocify({ context: '#lesson-content', selectors: 'h1,h2', smoothScroll: false });
    equal(f.find('#TOC a').length, 2);
    equal(f.find('#TOC a').first().text(), 'Introduction');
  });

  check('embedded R Markdown source download keeps its filename and payload', () => {
    const f = fixture('<a id="rmd-download-source">source</a><div id="rmd-source-code"></div>');
    f.find('#rmd-source-code').text(source);
    let download;
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () { download = { href: this.href, name: this.download }; };
    try {
      window.initializeSourceEmbed(filename);
      f.find('#rmd-download-source').trigger('click');
    } finally { HTMLAnchorElement.prototype.click = click; }
    equal(download.name, filename);
    equal(download.href, 'data:text/x-r-markdown;base64,' + source);
  });

  document.getElementById('result').textContent = btoa(JSON.stringify({ passed, failures }));
}

for (const [relative, variable, radio] of lessons) {
  const html = fs.readFileSync(path.join(root, ...relative.split('/')), 'utf8');
  test(relative + ': syntax, preservation, idempotence and unexpected-input rejection', () => {
    for (const script of scripts(html)) new vm.Script(script);
    assert.ok(hardenHtml(html, variable, radio) === html, 'Hardening must be idempotent');
    const baseline = execFileSync('git', ['show', `HEAD:${relative}`], { cwd: root, encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 });
    const normalize = (text) => text.replace(/\r\n/g, '\n');
    assert.ok(normalize(withoutPatchedBundles(html)) === normalize(withoutPatchedBundles(baseline)),
      'Content, navigation and source download must be unchanged outside the vendor bundles');
    assert.ok(normalize(hardenHtml(baseline, variable, radio)) === normalize(html),
      'Original output must produce exactly the checked-in hardened output');
    const upperTags = html.replace(/<(\/?)script\b/gi, '<$1SCRIPT');
    assert.equal(hardenHtml(upperTags, variable, radio), upperTags, 'Uppercase script tags must be recognized');
    assert.equal(scripts(upperTags).length, scripts(html).length);
    assert.equal(withoutPatchedBundles(upperTags).replace(/<(\/?)script\b/gi, '<$1script'),
      withoutPatchedBundles(html).replace(/<(\/?)script\b/gi, '<$1script'));
    const extendedCloseTags = html.replace(/<\/script>/gi, '</ScRiPt data-test="value" >');
    assert.equal(hardenHtml(extendedCloseTags, variable, radio), extendedCloseTags);
    assert.equal(scripts(extendedCloseTags).length, scripts(html).length);
    assert.equal(withoutPatchedBundles(extendedCloseTags).replace(/<\/script\b[^>]*>/gi, '</script>'),
      withoutPatchedBundles(html));
    assert.throws(() => hardenHtml(html.replace('Bootstrap v3.3.5', 'Bootstrap v9.9.9'), variable, radio), /Expected exactly one/);
    assert.throws(() => hardenHtml(html.replace('c.VERSION="3.3.5"', 'c.VERSION="9.9.9"'), variable, radio), /Unexpected Bootstrap bundle/);
    assert.throws(() => hardenHtml(html.replace('_sanitizeSelector:function', '_unexpected:function'), variable, radio), /Unexpected vendor patch/);
  });

  test(relative + ': actual embedded vendors in headless Chromium', { skip: !browser, timeout: 120000 }, async () => {
    const directory = path.join(__dirname, `.r-html-browser-${process.pid}-${path.basename(relative, '.html')}`);
    fs.mkdirSync(directory);
    let child;
    try {
      const selected = scripts(html).filter((script) =>
        /jQuery v3\.6\.0|Bootstrap v3\.3\.5|jQuery UI -|jquery Tocify -|window\.initializeSourceEmbed =/.test(script));
      assert.equal(selected.length, 5);
      const source = html.match(/<div id="rmd-source-code">([^<]+)<\/div>/)[1];
      const invocation = `(${browserChecks.toString()})(${radio},${JSON.stringify(source)},${JSON.stringify(path.basename(relative, '.html') + '.Rmd')});`;
      const harness = '<!doctype html><html><head><meta charset="utf-8"></head><body><pre id="result">PENDING</pre>' +
        selected.map((script) => `<script>${script}</script>` +
          (script.includes('Bootstrap v3.3.5') ? '<script>window.bootstrapTooltip=jQuery.fn.tooltip;</script>' : '')).join('') +
        `<script>jQuery(function(){${invocation}});</script></body></html>`;
      const file = path.join(directory, 'harness.html');
      fs.writeFileSync(file, harness);
      const output = path.join(directory, 'stdout.html');
      const descriptor = fs.openSync(output, 'w');
      try {
        child = spawn(browser, [
          '--headless=new', '--disable-gpu', '--disable-extensions', '--no-first-run',
          '--no-default-browser-check', '--disable-background-networking',
          '--virtual-time-budget=3000', '--dump-dom', `--user-data-dir=${path.join(directory, 'profile')}`,
          pathToFileURL(file).href,
        ], { windowsHide: true, stdio: ['ignore', descriptor, 'ignore'] });
        child.unref();
      } finally {
        fs.closeSync(descriptor);
      }
      let launchError;
      child.on('error', (error) => { launchError = error; });
      let encoded;
      const deadline = Date.now() + 40000;
      // Collect the completed report without waiting for background browser processes.
      while (Date.now() < deadline) {
        assert.ifError(launchError);
        const stdout = fs.readFileSync(output, 'utf8');
        encoded = stdout.match(/<pre id="result">([^<]+)<\/pre>/)?.[1];
        if (encoded && encoded !== 'PENDING') break;
        if (child.exitCode !== null) {
          assert.fail(`Browser exited (${child.exitCode}) before completing the embedded-vendor checks`);
        }
        await delay(100);
      }
      assert.ok(encoded && encoded !== 'PENDING', 'Browser must finish the embedded-vendor checks within 40 seconds');
      const report = JSON.parse(Buffer.from(encoded, 'base64').toString('utf8'));
      assert.deepEqual(report.failures, []);
      assert.equal(report.passed, radio ? 18 : 17);
    } finally {
      if (process.platform === 'win32' && child?.pid) {
        const pwsh = path.join(process.env.ProgramFiles || 'C:\\Program Files', 'PowerShell', '7', 'pwsh.exe');
        const profile = path.join(directory, 'profile').replace(/'/g, "''");
        const executable = path.basename(browser).replace(/'/g, "''");
        const cleanupScript = `
          $ErrorActionPreference='Stop'
          $owned=@(Get-CimInstance Win32_Process -Filter "Name='${executable}'" |
            Where-Object { $_.CommandLine -and $_.CommandLine.Contains('${profile}') })
          foreach($item in $owned) {
            try {
              Stop-Process -Id $item.ProcessId -Force
            } catch {
              if($_.FullyQualifiedErrorId -ne 'NoProcessFoundForGivenId,Microsoft.PowerShell.Commands.StopProcessCommand') { throw }
            }
          }
          exit 0
        `;
        const cleanupLog = path.join(directory, 'cleanup.log');
        const log = fs.openSync(cleanupLog, 'w');
        let cleanup;
        try {
          cleanup = spawnSync(fs.existsSync(pwsh) ? pwsh : 'powershell.exe', [
            '-NoProfile', '-NonInteractive', '-Command', cleanupScript,
          ], { timeout: 20000, windowsHide: true, stdio: ['ignore', log, log] });
        } finally {
          fs.closeSync(log);
        }
        assert.ifError(cleanup.error);
        assert.equal(cleanup.status, 0, fs.readFileSync(cleanupLog, 'utf8'));
      } else if (child && child.exitCode === null) {
        child.kill();
      }
      if (child && child.exitCode === null && child.signalCode === null) child.kill();
      await fs.promises.rm(directory, { recursive: true, force: true, maxRetries: 10, retryDelay: 250 });
    }
  });
}
