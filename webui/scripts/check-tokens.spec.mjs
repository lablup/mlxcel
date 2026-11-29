// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
/* global URL, console */
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { collectPackageStylesheets, collectSources, findTokenViolations, varReads } from './check-tokens.mjs';

const webuiRoot = resolve(fileURLToPath(new URL('.', import.meta.url)), '..');
const realSources = collectSources(webuiRoot);
const packages = collectPackageStylesheets(webuiRoot);

// A minimal world: one built theme per family defining the shared tokens, scoped as the built themes are.
const BUILT = ['mlxcel', 'mlxcel-glass'].map((name) => ({
  path: `src/design-system/themes/built/${name}.css`,
  source: `@layer astryx-theme { @scope ([data-astryx-theme="${name}"]) to ([data-astryx-theme]) { :scope { --color-text-primary: red; --spacing-2: 0.5rem; } } }`,
}));
const TOKENS = { path: 'src/design-system/tokens.css', source: ':root { --mx-padding-2: var(--spacing-2); --mx-gap-2: var(--spacing-2); --font-size-sm: 0.875rem; } /* design-token-allow: fixture scale */' };

function scan(path, source, extra = []) {
  return findTokenViolations([...BUILT, TOKENS, ...extra, { path, source }]);
}

/** Prints one identifiable line per planted violation, so the run's output documents what each rule caught. */
function rules(label, violations) {
  for (const violation of violations) console.log(`[self-test] ${label}: ${violation.rule}@${violation.path}:${violation.line} ${violation.message}`);
  return violations.map((violation) => `${violation.rule}@${violation.line}`);
}

test('the checked-in WebUI tree passes', () => {
  assert.ok(packages.length >= 4, 'the ui-common and Astryx package stylesheets are loaded');
  assert.ok(realSources.some((source) => source.path === 'src/design-system/themes/built/mlxcel-glass.css'), 'the built themes are scanned');
  assert.deepEqual(findTokenViolations(realSources, packages), []);
});

test('an unresolved read planted into the real tokens.css fails the gate', () => {
  const sources = collectSources(webuiRoot);
  const tokens = sources.find((source) => source.path === 'src/design-system/tokens.css');
  assert.ok(tokens, 'tokens.css is scanned');
  tokens.source += '\n.planted { color: var(--mx-color-not-a-token); }\n';
  const violations = findTokenViolations(sources, packages);
  assert.deepEqual(rules('planted in tokens.css', violations), [`unresolved-token@${tokens.source.split('\n').length - 1}`]);
  assert.match(violations[0].message, /mlxcel\/light, mlxcel\/dark, glass\/light, glass\/dark/);
});

test('a token defined for one family only fails where it is read for every family, and passes inside that family', () => {
  const glassOnly = { path: 'src/design-system/themes/glass.css', source: ':root[data-theme-family="glass"] { --mx-glass-only: 1px; }' };
  const unscoped = scan('src/features/example.css', '.row { border-width: var(--mx-glass-only); }', [glassOnly]);
  assert.deepEqual(rules('glass-only token read unscoped', unscoped), ['unresolved-token@1']);
  assert.match(unscoped[0].message, /mlxcel\/light, mlxcel\/dark \(family\/scheme\)/);
  assert.deepEqual(scan('src/features/example.css', ':root[data-theme-family="glass"] .row { border-width: var(--mx-glass-only); }', [glassOnly]), []);
  // An Astryx theme scope narrows the same way the family attribute does.
  assert.deepEqual(scan('src/features/example.css', '[data-astryx-theme="mlxcel-glass"] .row { border-width: var(--mx-glass-only); }', [glassOnly]), []);
});

test('a token defined for the dark scheme only fails in light, and a negated selector does not narrow', () => {
  const darkOnly = { path: 'src/design-system/themes/mlxcel.css', source: ':root[data-theme="dark"] { --mx-dark-only: 1px; }' };
  const violations = scan('src/features/example.css', '.row { border-width: var(--mx-dark-only); }\n:root:not([data-theme="light"]) .row { border-width: var(--mx-dark-only); }', [darkOnly]);
  assert.deepEqual(rules('dark-only token read in light', violations), ['unresolved-token@1', 'unresolved-token@2']);
  assert.match(violations[0].message, /mlxcel\/light, glass\/light/);
  assert.deepEqual(scan('src/features/example.css', ':root[data-theme="dark"] .row { border-width: var(--mx-dark-only); }', [darkOnly]), []);
});

test('a fallback resolves a read only when the fallback itself resolves', () => {
  assert.deepEqual(scan('src/features/example.css', '.row { width: var(--mx-missing, 2px); color: var(--mx-missing, var(--color-text-primary)); }'), []);
  const violations = scan('src/features/example.css', '.row { color: var(--mx-missing, var(--mx-also-missing, var(--mx-third))); }');
  assert.deepEqual(rules('fallback that does not resolve', violations), ['unresolved-token@1']);
  assert.deepEqual(varReads('var(--a, var(--b, 1px)) var(--c)').map((read) => [read.name, read.fallback?.trim()]), [['--a', 'var(--b, 1px)'], ['--c', undefined]]);
});

test('a read inside @keyframes must resolve too, and a keyframe defines no token', () => {
  const violations = scan('src/features/example.css', '@keyframes k { from { color: var(--mx-kf-missing); --mx-kf-only: red; } }\n.row { color: var(--mx-kf-only); }');
  assert.deepEqual(rules('keyframe read', violations), ['unresolved-token@1', 'unresolved-token@2']);
});

test('a token read in TypeScript must resolve too', () => {
  const violations = scan('src/features/example.tsx', "export const fill = 'var(--mx-not-defined)';");
  assert.deepEqual(rules('TypeScript read', violations), ['unresolved-token@1']);
});

test('padding reads the padding ladder, and gap, margin and inset read the gap ladder', () => {
  const source = [
    '.a { gap: var(--mx-padding-2); }',
    '.b { margin-inline: var(--mx-padding-2); }',
    '.c { inset-block-start: var(--mx-padding-2); }',
    '.d { padding: var(--mx-padding-2) var(--mx-gap-2); }',
    '.e { padding-block: var(--mx-padding-2); gap: var(--mx-gap-2); margin: 0 var(--mx-gap-2); }',
  ].join('\n');
  assert.deepEqual(rules('spacing ladders', scan('src/features/example.css', source)), ['padding-in-gap@1', 'padding-in-gap@2', 'padding-in-gap@3', 'gap-in-padding@4']);
});

test('a raw hex color fails in product CSS and is allowed only as a token definition in the theme files', () => {
  const violations = scan('src/features/example.css', '.a { color: #ff0000; }\n.b { --mx-local: #abc; }\n.c { background: url(#mask); }');
  assert.deepEqual(rules('raw hex in a feature stylesheet', violations), ['raw-hex@1', 'raw-hex@2']);
  const theme = scan('src/design-system/themes/mlxcel.css', ':root { --mx-x: light-dark(#ffffff, #abcdef); }\n:root { color: #ffffff; }');
  assert.deepEqual(rules('raw hex outside a token definition', theme), ['raw-hex@2']);
  // A hex in a comment is not a color.
  assert.deepEqual(scan('src/features/example.css', '/* #3526 */ .a { color: var(--color-text-primary); }'), []);
});

test('a literal font size fails; the type scale, inherit and a computed token pass', () => {
  const source = [
    '.a { font-size: 0.8rem; }',
    '.b { font-size: 12px; }',
    '.c { font-size: small; }',
    '.d { font: 600 1rem/1.5 system-ui; }',
    '.e { font-size: var(--font-size-sm); font: inherit; }',
    '.f { font-size: calc(var(--font-size-sm) * 0.9); font-size: inherit; }',
  ].join('\n');
  assert.deepEqual(rules('literal font sizes', scan('src/features/example.css', source)), ['raw-font-size@1', 'raw-font-size@2', 'raw-font-size@3', 'raw-font-size@4']);
});

test('the escape hatch needs a written reason on the same or the preceding line', () => {
  const source = [
    '.a { font-size: 0.8rem; } /* design-token-allow: a reasoned exemption */',
    '/* design-token-allow: the next line is exempt */',
    '.b { color: #fff; }',
    '.c { font-size: 0.8rem; } /* design-token-allow: */',
    '.d { color: #fff; } /* design-token-allow */',
  ].join('\n');
  assert.deepEqual(rules('allow comments', scan('src/features/example.css', source)), ['allow-without-reason@4', 'raw-font-size@4', 'allow-without-reason@5', 'raw-hex@5']);
  // A marker trailing one declaration does not carry over to the next line.
  const trailing = '.a { font-size: 0.8rem; } /* design-token-allow: only this line */\n.b { font-size: 0.9rem; }';
  assert.deepEqual(rules('trailing allow comment', scan('src/features/example.css', trailing)), ['raw-font-size@2']);
});

test('a symlinked directory loop under src/ is not followed', () => {
  const root = mkdtempSync(join(tmpdir(), 'check-tokens-loop-'));
  try {
    mkdirSync(join(root, 'src'));
    writeFileSync(join(root, 'src', 'a.css'), '.a { color: red; }\n');
    symlinkSync(join(root, 'src'), join(root, 'src', 'loop'), 'dir');
    const paths = collectSources(root).map((source) => source.path);
    console.log(`[self-test] symlink loop: collected ${paths.join(', ')}`);
    assert.deepEqual(paths, ['src/a.css']);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
