// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
/* global URL, console */
// Runs the real eslint.config.js over planted text at real paths, so the test covers the rules
// and the path globs that apply them. Typed linting needs a path inside the TypeScript project,
// hence existing files with replaced text rather than invented names.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { ESLint } from 'eslint';

const cwd = resolve(fileURLToPath(new URL('.', import.meta.url)), '..');
const eslint = new ESLint({ cwd });
const FEATURE = 'src/features/models/columns.tsx';
const GALLERY = 'src/gallery.tsx';
const SHELL = 'src/app.tsx';
const DESIGN_SYSTEM = 'src/design-system/common-content.tsx';
const FEATURE_TEST = 'src/features/chat/chat.test.tsx';

async function lint(filePath, text) {
  const [result] = await eslint.lintText(text, { filePath: resolve(cwd, filePath) });
  return result.messages;
}

/** The design-grammar findings, printed one line each so the run documents what each rule caught. */
async function grammar(label, filePath, text) {
  const messages = (await lint(filePath, text)).filter((message) => message.ruleId?.startsWith('design-grammar/'));
  for (const message of messages) console.log(`[self-test] ${label}: ${message.ruleId}@${filePath}:${message.line} ${message.message}`);
  return messages.map((message) => `${message.ruleId}@${message.line}`);
}

const RAW = [
  "import React from 'react';",
  'export function Planted(): React.JSX.Element {',
  '  return <>',
  '    <button type="button">Go</button>',
  '    <select><option>One</option></select>',
  '    <input type="checkbox" />',
  "    <input type={'checkbox'} />",
  '    <dialog open />',
  '    <input type="text" />',
  "    {React.createElement('button', null, 'Go')}",
  "    {React.createElement('input', { type: 'checkbox' })}",
  "    {React.createElement('input', { type: 'text' })}",
  '  </>;',
  '}',
  '',
].join('\n');

test('a feature module may not import @lablup/ui-common in any form', async () => {
  const text = [
    "import { Button } from '@lablup/ui-common/Button';",
    "import type { ThemeProps } from '@lablup/ui-common';",
    "export { Badge } from '@lablup/ui-common/Badge';",
    "export const lazy = (): Promise<unknown> => import('@lablup/ui-common/Table');",
    "export type Lab = typeof import('@lablup/ui-common/lab');",
    'void Button;',
    'export type { ThemeProps };',
    '',
  ].join('\n');
  const rule = 'design-grammar/no-ui-common-in-features';
  assert.deepEqual(await grammar('feature import', FEATURE, text), [`${rule}@1`, `${rule}@2`, `${rule}@3`, `${rule}@4`, `${rule}@5`]);
  assert.deepEqual(await grammar('gallery import', GALLERY, "import { Button } from '@lablup/ui-common/Button';\nvoid Button;\n"), [`${rule}@1`]);
  // The adapter seam and the first-paint modules may import the package.
  assert.deepEqual(await grammar('seam import', DESIGN_SYSTEM, "import { Button } from '@lablup/ui-common/Button';\nvoid Button;\n"), []);
});

test('raw <button>, <select>, checkbox <input> and <dialog> fail outside src/design-system/', async () => {
  const rule = 'design-grammar/no-raw-controls';
  const expected = [`${rule}@4`, `${rule}@5`, `${rule}@6`, `${rule}@7`, `${rule}@8`, `${rule}@10`, `${rule}@11`];
  assert.deepEqual(await grammar('raw controls in a feature', FEATURE, RAW), expected);
  assert.deepEqual(await grammar('raw controls in a first-paint module', SHELL, RAW), expected);
});

test('the same raw controls pass inside src/design-system/ and in test files', async () => {
  assert.deepEqual(await grammar('raw controls in the design system', DESIGN_SYSTEM, RAW), []);
  assert.deepEqual(await grammar('raw controls in a test fixture', FEATURE_TEST, RAW), []);
});

test('a disable comment silences the raw-control rule only for its line', async () => {
  const text = RAW.replace('    <button type="button">Go</button>', '    {/* eslint-disable-next-line design-grammar/no-raw-controls -- planted reason */}\n    <button type="button">Go</button>');
  const findings = await grammar('raw controls with one disable', FEATURE, text);
  assert.equal(findings.length, 6);
  assert.ok(!findings.includes('design-grammar/no-raw-controls@5'));
});

test('a disable comment without a reason is itself a finding', async () => {
  const text = RAW.replace('    <button type="button">Go</button>', '    {/* eslint-disable-next-line design-grammar/no-raw-controls */}\n    <button type="button">Go</button>');
  const findings = await grammar('disable without a reason', FEATURE, text);
  assert.ok(findings.includes('design-grammar/disable-needs-reason@4'), findings.join(', '));
});

test('a disable comment that names no rule needs a reason too, since it silences every rule', async () => {
  const text = RAW.replace('    <button type="button">Go</button>', '    {/* eslint-disable-next-line */}\n    <button type="button">Go</button>');
  const findings = await grammar('bare disable without a reason', FEATURE, text);
  assert.ok(findings.includes('design-grammar/disable-needs-reason@4'), findings.join(', '));
  const reasoned = RAW.replace('    <button type="button">Go</button>', '    {/* eslint-disable-next-line -- planted reason */}\n    <button type="button">Go</button>');
  assert.ok(!(await grammar('bare disable with a reason', FEATURE, reasoned)).includes('design-grammar/disable-needs-reason@4'));
});

test('no source file carries a file-wide disable that names no rule', () => {
  // `/* eslint-disable */` also silences disable-needs-reason for the file it opens, so the lint
  // cannot report it; this scan does.
  const files = [];
  const walk = (directory) => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const full = join(directory, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (/\.(?:ts|tsx|js|mjs)$/.test(entry.name)) files.push(full);
    }
  };
  const BARE = /\/\*\s*eslint-disable\s*\*\/|\/\/\s*eslint-disable\s*$/m;
  // The scan itself fails on a planted file-wide disable, and leaves the named and reasoned forms alone.
  assert.ok(BARE.test("/* eslint-disable */\nexport {};\n") && BARE.test("// eslint-disable\nexport {};\n"));
  assert.ok(!BARE.test('/* eslint-disable design-grammar/no-raw-controls -- reason */') && !BARE.test('// eslint-disable-next-line -- reason'));
  walk(resolve(cwd, 'src'));
  const bare = files.filter((file) => BARE.test(readFileSync(file, 'utf8')));
  assert.deepEqual(bare, []);
});

test('the checked-in tree is clean under both rules', async () => {
  const results = await eslint.lintFiles(['src/features', 'src/gallery.tsx', 'src/app.tsx', 'src/command-palette.tsx', 'src/provider-surfaces.tsx']);
  const findings = results.flatMap((result) => result.messages.filter((message) => message.ruleId?.startsWith('design-grammar/')).map((message) => `${result.filePath}:${message.line}`));
  assert.deepEqual(findings, []);
});
