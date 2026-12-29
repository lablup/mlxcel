// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { describe, expect, it, vi } from 'vitest';
import { changedSegments, lineBlocks } from './denoising-diff';

const joined = (previous: string, next: string): string => changedSegments(previous, next).map((segment) => segment.text).join('');
const marked = (previous: string, next: string): string[] => changedSegments(previous, next).filter((segment) => segment.changed).map((segment) => segment.text);

describe('changedSegments', () => {
  it.each([
    ['a first snapshot', '', 'Hello there', ['Hello there']],
    ['no change', 'Hello there', 'Hello there', []],
    ['an appended word', 'The cat', 'The cat sat', ['sat']],
    ['a replaced word', 'The cat sat', 'The dog sat', ['dog']],
    ['the new letters of a word', 'I saw the cat', 'I saw they cat', ['y']],
    ['all of a different word that shares a letter', 'the blue sky', 'the because sky', ['because']],
    ['two separate words', 'one two three four', 'one 2 three 4', ['2', '4']],
    ['an inserted word that shifts the rest', 'The cat sat down', 'The old cat sat down', ['old']],
    ['a removed end', 'Hello there, you', 'Hello there', []],
    ['everything removed', 'Hello', '', []],
    ['Korean text', '오늘 날씨가 좋아요', '오늘 날씨는 좋아요', ['는']],
    ['decomposed Korean text', '날씨가 좋아요'.normalize('NFD'), '날씨는 좋아요'.normalize('NFD'), ['는'.normalize('NFD')]],
    ['Chinese text without spaces', '今天天气很好', '今天天气不好', ['不']],
    ['a letter that gained an accent', 'a cafe here', 'a cafe\u0301 here', ['e\u0301']],
    ['only a space', 'a b', 'a  b', []],
  ] as const)('marks %s', (_name, previous, next, expected) => {
    expect(joined(previous, next)).toBe(next);
    expect(marked(previous, next)).toEqual(expected);
  });
  it('never cuts a surrogate pair or a joined emoji', () => {
    // 😀 and 😁 share their high surrogate; the family and the couple share their first person.
    expect(marked('ok 😀', 'ok 😁')).toEqual(['😁']);
    expect(marked('hi 👨‍👩‍👧 bye', 'hi 👨‍👩‍👦 bye')).toEqual(['👨‍👩‍👦']);
    const tail = '😀'.repeat(200);
    for (const segment of changedSegments(`${tail}a${tail}`, `${tail}b${tail}`)) expect(segment.text.isWellFormed()).toBe(true);
  });
  it('returns the snapshot unchanged when joined, for random edits', () => {
    let seed = 7;
    const random = (limit: number): number => { seed = (seed * 48271) % 2147483647; return seed % limit; };
    const alphabet = ['a', 'b', 'the ', 'word', ' ', '\n', '한', '글', '😀', '.', '中'];
    let previous = '';
    for (let step = 0; step < 300; step++) {
      const next = previous.slice(0, random(previous.length + 1)) + Array.from({ length: random(30) }, () => alphabet[random(alphabet.length)]).join('');
      expect(joined(previous, next)).toBe(next);
      previous = next;
    }
  });
  it('marks a large difference as one run instead of comparing inside it', () => {
    const head = 'kept '.repeat(40_000);
    expect(marked(`${head}${'a b '.repeat(3_000)}`, `${head}${'c d '.repeat(3_000)}`)).toHaveLength(1);
    // A long unchanged head does not stop a small change from being compared.
    expect(marked(`${head}old`, `${head}new`)).toEqual(['new']);
  });
  it('marks no settled text around a large difference without spaces, and cuts no emoji there', () => {
    const settled = '今天天气很好'.repeat(50);
    const [old, fresh] = ['旧'.repeat(600), '新'.repeat(600)];
    expect(marked(`${settled}${old}${settled}`, `${settled}${fresh}${settled}`)).toEqual([fresh]);
    // The two families share everything but their last person.
    const family = '👨‍👩‍👧'; const other = '👨‍👩‍👦';
    expect(marked(`x${family.repeat(40)}${'a'.repeat(5000)}`, `x${family.repeat(39)}${other}${'b'.repeat(5000)}`)).toEqual([`${other}${'b'.repeat(5000)}`]);
  });
  it('still loads and compares in a browser without Intl.Segmenter', async () => {
    vi.resetModules();
    vi.stubGlobal('Intl', Object.fromEntries(Object.getOwnPropertyNames(Intl).filter((name) => name !== 'Segmenter').map((name) => [name, Reflect.get(Intl, name) as unknown])));
    try {
      expect('Segmenter' in Intl).toBe(false);
      const fallback = await import('./denoising-diff');
      const runs = fallback.changedSegments('ok 😀 오늘 날씨가', 'ok 😁 오늘 날씨는');
      expect(runs.filter((run) => run.changed).map((run) => run.text)).toEqual(['😁', '는']);
      expect(runs.map((run) => run.text).join('')).toBe('ok 😁 오늘 날씨는');
    } finally { vi.unstubAllGlobals(); vi.resetModules(); }
  });
});

describe('lineBlocks', () => {
  const text = (blocks: ReturnType<typeof lineBlocks>): string[] => blocks.map((block) => block.map((run) => run.text).join(''));
  it('cuts a long text after whole lines and keeps every character and mark', () => {
    const settled = Array.from({ length: 200 }, (_, line) => `Line ${line} ${'שלום '.repeat(20)}`).join('\n');
    const runs = changedSegments(`${settled}\nold end`, `${settled}\nnew\n\nend\n`);
    const blocks = lineBlocks(runs);
    expect(text(blocks).join('')).toBe(`${settled}\nnew\n\nend\n`);
    expect(blocks.length).toBeGreaterThan(10);
    for (const block of text(blocks).slice(0, -1)) { expect(block.endsWith('\n')).toBe(true); expect(block.length).toBeGreaterThan(1_024); expect(block.length).toBeLessThan(1_300); }
    expect(blocks.flat().filter((run) => run.changed).map((run) => run.text).join('|')).toBe(runs.filter((run) => run.changed).map((run) => run.text).join('|'));
  });
  it('leaves the blocks before a change as they were', () => {
    const settled = 'one line of text\n'.repeat(500);
    const [first, second] = ['a draft', 'another\nlonger draft'].map((end) => text(lineBlocks([{ text: settled, changed: false }, { text: end, changed: true }])));
    expect(second.slice(0, -1)).toEqual(first.slice(0, -1));
    expect(first.length).toBeGreaterThan(5);
  });
  it('makes few blocks of any text, and one of a text without line breaks', () => {
    expect(lineBlocks([])).toEqual([]);
    expect(text(lineBlocks([{ text: 'x'.repeat(65_536), changed: true }]))).toHaveLength(1);
    expect(lineBlocks(Array.from({ length: 1_000 }, (_, index) => ({ text: '\n'.repeat(65), changed: index % 2 === 0 }))).length).toBeLessThanOrEqual(64);
  });
});
