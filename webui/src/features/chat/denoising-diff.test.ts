// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { describe, expect, it } from 'vitest';
import { changedSegments } from './denoising-diff';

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
    ['Chinese text without spaces', '今天天气很好', '今天天气不好', ['不']],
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
});
