// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { markdownParts, redrawnLength, SafeMarkdown } from './markdown';
let host: HTMLDivElement;
let root: Root;
beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); host = document.createElement('div'); document.body.append(host); root = createRoot(host); });
afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals(); });
async function render(text: string, streaming = false) { await act(async () => { root.render(<SafeMarkdown text={text} streaming={streaming} locale="en" />); }); }
it('keeps hostile HTML inert, blocks every image scheme and permits only credential-free HTTP(S) links', async () => {
  await render('<img src=x onerror=alert(1)>\n![remote](https://tracker.test/image) ![inline](data:image/png;base64,eA==)\n[bad](javascript:alert) [data](data:text/html,x) [file](file:///etc/passwd) [relative](/x) [credentials](https://user:secret@example.test) [mail](mailto:a@example.test) [good](https://example.test/a)\n\n[defined][1]\n\n[1]: javascript:alert(1)');
  expect(host.querySelectorAll('img,script,iframe,svg,[src],[style*="url"]')).toHaveLength(0);
  expect(host.textContent).toContain('<img src=x onerror=alert(1)>'); expect(host.textContent).toContain('Image omitted: remote');
  const links = host.querySelectorAll('a'); expect(links).toHaveLength(1); expect(links[0].href).toBe('https://example.test/a'); expect(links[0].rel).toBe('noopener noreferrer'); expect(links[0].target).toBe('_blank');
});
it('gives a message no document role and breaks its lines where the model did', async () => {
  await render('one\ntwo\n\nthree');
  expect(host.querySelector('[role="document"]')).toBeNull();
  expect([...host.querySelectorAll('p')].map((p) => p.textContent)).toEqual(['one\ntwo', 'three']);
});
it('draws a task list with check boxes that name their item and cannot be changed', async () => {
  await render('- [x] done\n- [ ] open');
  const boxes = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')];
  expect(boxes.map((box) => [box.checked, box.getAttribute('aria-readonly'), document.getElementById(box.getAttribute('aria-labelledby') ?? '')?.textContent])).toEqual([[true, 'true', 'done'], [false, 'true', 'open']]);
  await act(async () => { boxes[0].click(); });
  expect(boxes[0].checked).toBe(true);
});
it('renders the documented text subset without overriding page heading hierarchy', async () => {
  await render('# Heading\n**bold** *emphasis* `code`\n- one\n- two');
  expect(host.querySelectorAll('h1,h2,h3')).toHaveLength(0); expect(host.querySelector('strong')?.textContent).toBe('Heading');
  expect(host.querySelector('em')?.textContent).toBe('emphasis'); expect(host.querySelectorAll('li')).toHaveLength(2);
});
it('leaves unfinished streaming code plain and copies via the shared ui-common button', async () => {
  const writeText = vi.fn().mockResolvedValue(undefined); Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  await render('```js\nconst x = "<script>";', true);
  expect(host.querySelector('pre code')?.textContent).toBe('const x = "<script>";'); expect(host.querySelectorAll('pre span')).toHaveLength(0);
  const button = host.querySelector('button'); if (!button) throw new Error('Missing copy button'); expect(button.classList.contains('astryx-button')).toBe(true);
  await act(async () => { button.click(); await Promise.resolve(); await Promise.resolve(); }); expect(writeText).toHaveBeenCalledWith('const x = "<script>";'); expect(button.textContent).toBe('Copy code'); expect(button.getAttribute('data-feedback')).toBe('success');
});
it('highlights every closed block and leaves only the unfinished one plain, while streaming and when truncated', async () => {
  const block = '```js\nconst x = 1;\n```';
  const highlighted = (): boolean[] => [...host.querySelectorAll('pre code')].map((code) => code.querySelector('span') !== null);
  // The unfinished block holds the same code as the closed one above it.
  await render(`${block}\n\ntext\n\n${block}\n\n\`\`\`js\nconst y`, true); await vi.waitFor(() => expect(highlighted()).toEqual([true, true, false]));
  await render(`${block}\n\n- item\n  \`\`\`js\n  const x = 2;`, true); await vi.waitFor(() => expect(highlighted()).toEqual([true, false]));
  await render(`${block}\n\n${'word '.repeat(20_000)}`); await vi.waitFor(() => expect(highlighted()).toEqual([true]));
  await render('```js\nconst x = 1;'); await vi.waitFor(() => expect(highlighted()).toEqual([true]));
});
it('says how much the next token redraws: the whole of one list, not a finished part or open code', () => {
  const prose = 'word '.repeat(300);
  const looseList = Array.from({ length: 300 }, (_, index) => `- item ${index}`).join('\n\n');
  expect(redrawnLength(`${prose}\n\nshort`)).toBeLessThan(20);
  expect(redrawnLength(looseList)).toBeGreaterThanOrEqual(looseList.length);
  // Many short lines cost more than their characters.
  expect(redrawnLength('- a\n'.repeat(1000))).toBeGreaterThan(16_000);
  expect(redrawnLength(`${prose}\n\n\`\`\`js\n${'let a;\n\n'.repeat(500)}`)).toBeLessThan(40);
});

it('cuts long text only where a new block starts, and keeps the parts before the last one', () => {
  const long = 'word '.repeat(300).trim();
  const parts = (text: string): string[] => markdownParts(text.split('\n')).parts;
  expect(parts(`${long}\n\nnext\n\nsame part`)).toEqual([`${long}\n`, 'next\n\nsame part']);
  // A list goes on after a blank line, also while its next marker is still arriving; a fence holds blank lines.
  for (const text of [`- ${long}\n\n- b`, `1. ${long}\n\n2`, `1. ${long}\n\n   more`, `- ${long}\n\n*`, `\`\`\`\n${long}\n\nx\n\`\`\``, `${long}\n\n[a]: https://example.test/`]) expect(parts(text)).toEqual([text]);
  expect(parts(`- ${long}\n\n**bold**`)).toHaveLength(2);
  const text = `${long}\n\n1. a\n\n2. b\n\n${long}\n\n\`\`\`\ncode\n\n\`\`\`\n\n${long}\n\nend`;
  for (let end = 0; end < text.length; end += 7) {
    const before = parts(text.slice(0, end)); const after = parts(text.slice(0, end + 7));
    expect(after.slice(0, before.length - 1)).toEqual(before.slice(0, -1));
  }
});
it('reads fences and link definitions as the parser does', () => {
  const long = 'word '.repeat(300).trim();
  const parts = (text: string): string[] => markdownParts(text.split('\n')).parts;
  // Four spaces in, the marks are text outside a list and a fence inside one.
  expect(parts(`text\n    \`\`\`\n${long}\n\nnext`)).toHaveLength(2);
  expect(parts(`- a\n    \`\`\`\n${long}\n\nnext`)).toHaveLength(1);
  // Marks four spaces in do not end a fence.
  expect(parts(`\`\`\`\n${long}\n    \`\`\`\n\nnext`)).toHaveLength(1);
  expect(parts(`${long}\n\n[a\\]b]: https://example.test/`)).toHaveLength(1);
});
it('keeps code between fences on one line apart from the text after it', async () => {
  await render('```npm install```\n\nThen **run** it.\n\n- ``` ls ``` lists');
  expect(host.querySelectorAll('pre')).toHaveLength(0);
  expect([...host.querySelectorAll('code')].map((code) => code.textContent?.trim())).toEqual(['npm install', 'ls']);
  expect(host.querySelector('strong')?.textContent).toBe('run');
});
it('ends the display at a line that would open thousands of columns or lists', async () => {
  const note = (): boolean => host.textContent?.includes('Display truncated') ?? false;
  await render(`before\n\na|b\n-|-\n${'|'.repeat(60_000)}`); expect(host.querySelectorAll('td').length).toBeLessThan(10); expect(host.textContent).toContain('before'); expect(note()).toBe(true);
  await render(`${'a|'.repeat(20_000)}\n${'-|'.repeat(20_000)}\n1|2`); expect(host.querySelector('table')).toBeNull(); expect(note()).toBe(true);
  await render(`${'- '.repeat(99)}x\n`.repeat(300)); expect(host.querySelectorAll('li').length).toBeLessThan(1000); expect(note()).toBe(true);
  // Outside a table the bars are text, and a rule opens no list.
  await render(`\`\`\`js\n${'a||b;'.repeat(1000)}\n\`\`\`\n\n${`${'- '.repeat(40)}\n\n`.repeat(300)}end`); expect(host.textContent).toContain('end'); expect(note()).toBe(false);
});
it('bounds display of large input and pathological unmatched delimiters', async () => {
  await render('['.repeat(100_000)); expect(host.textContent?.length).toBeLessThan(66_000); expect(host.textContent).toContain('Display truncated');
  await render('line\n\n'.repeat(4000)); expect(host.querySelectorAll('.chat-markdown p:not(.chat-markdown-note)')).toHaveLength(2048); expect(host.textContent).toContain('Display truncated');
});
it('draws tables and ordered lists, and keeps raw HTML in a table cell as text', async () => {
  await render('| a | b |\n|---|---|\n| <i>x</i> | 2 |\n\n1. one\n2. two');
  expect(host.querySelectorAll('table')).toHaveLength(1); expect(host.querySelectorAll('ol > li')).toHaveLength(2);
  expect(host.querySelector('i')).toBeNull(); expect(host.querySelector('td')?.textContent).toBe('<i>x</i>');
});
