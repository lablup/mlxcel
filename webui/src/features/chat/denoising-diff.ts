// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// Which characters of a denoising snapshot are new since the previous one. The server sends whole
// snapshots, so the difference is computed here (docs/webui/chat.md#denoising-previews).

export interface Segment { readonly text: string; readonly changed: boolean }

/** Work bounds per snapshot. A larger difference is one changed run, without a comparison inside it. */
const MAX_COMPARED_CHARACTERS = 8_192;
const MAX_COMPARED_CELLS = 250_000;
/** How far the changed region grows to reach whitespace, so words are compared whole. */
const MAX_WORD_CHARACTERS = 64;

const graphemeSegmenter = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
const graphemes = (text: string): string[] => Array.from(graphemeSegmenter.segment(text), (item) => item.segment);
const WORD = /^[\p{L}\p{N}\p{M}_]+$/u;
// Scripts written without spaces: each character is its own unit.
const UNSPACED = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u;
const SPACE = /\s/u;

/** Words, single characters of unspaced scripts, and single spaces or symbols. */
function units(text: string): string[] {
  const result: string[] = [];
  let word = '';
  for (const grapheme of graphemes(text)) {
    if (WORD.test(grapheme) && !UNSPACED.test(grapheme)) { word += grapheme; continue; }
    if (word) { result.push(word); word = ''; }
    result.push(grapheme);
  }
  if (word) result.push(word);
  return result;
}

/**
 * The part of `next` that differs from `previous` once their common ends are removed. Words that
 * share less than half are different words, and `next` is marked whole: a shared letter at one end
 * would only cut the mark short.
 */
function insideWord(previous: string, next: string): Segment[] {
  const before = graphemes(previous);
  const after = graphemes(next);
  const shortest = Math.min(before.length, after.length);
  let start = 0;
  while (start < shortest && before[start] === after[start]) start++;
  let end = 0;
  while (end < shortest - start && before[before.length - 1 - end] === after[after.length - 1 - end]) end++;
  if ((start + end) * 2 < Math.max(before.length, after.length)) return [{ text: next, changed: true }];
  const stop = after.length - end;
  return [
    { text: after.slice(0, start).join(''), changed: false },
    { text: after.slice(start, stop).join(''), changed: true },
    { text: after.slice(stop).join(''), changed: false },
  ];
}

/** Longest common subsequence over units; a word replaced by one other word is compared by character. */
function compareRegion(previous: string, next: string): Segment[] {
  if (!next) return [];
  const whole = [{ text: next, changed: true }];
  if (!previous || previous.length + next.length > MAX_COMPARED_CHARACTERS) return whole;
  const before = units(previous);
  const after = units(next);
  const width = after.length + 1;
  if ((before.length + 1) * width > MAX_COMPARED_CELLS) return whole;
  const lengths = new Uint16Array((before.length + 1) * width);
  for (let row = before.length - 1; row >= 0; row--) {
    for (let column = after.length - 1; column >= 0; column--) {
      lengths[row * width + column] = before[row] === after[column]
        ? lengths[(row + 1) * width + column + 1] + 1
        : Math.max(lengths[(row + 1) * width + column], lengths[row * width + column + 1]);
    }
  }
  const segments: Segment[] = [];
  let row = 0;
  let column = 0;
  while (column < after.length) {
    const fromRow = row;
    const fromColumn = column;
    while (row < before.length && column < after.length && before[row] !== after[column]) {
      if (lengths[(row + 1) * width + column] >= lengths[row * width + column + 1]) row++; else column++;
    }
    if (row === before.length) column = after.length;
    if (row - fromRow === 1 && column - fromColumn === 1) segments.push(...insideWord(before[fromRow], after[fromColumn]));
    else segments.push({ text: after.slice(fromColumn, column).join(''), changed: true });
    if (column < after.length) { segments.push({ text: after[column], changed: false }); row++; column++; }
  }
  return segments;
}

function merge(runs: readonly Segment[]): Segment[] {
  const merged: Array<{ text: string; changed: boolean }> = [];
  for (const run of runs) {
    const last = merged.at(-1);
    if (last?.changed === run.changed) last.text += run.text;
    else if (run.text) merged.push({ ...run });
  }
  return merged;
}
/** Space around a changed run is not marked: there is nothing to see in it but the underline. */
function withoutOuterSpace(run: Segment): Segment[] {
  if (!run.changed) return [run];
  const text = run.text.trim();
  const start = run.text.indexOf(text);
  return [{ text: run.text.slice(0, start), changed: false }, { text, changed: true }, { text: run.text.slice(start + text.length), changed: false }];
}

const isLowSurrogate = (text: string, index: number): boolean => { const code = text.charCodeAt(index); return code >= 0xdc00 && code <= 0xdfff; };

/**
 * `next` cut into runs that did or did not change since `previous`. The runs joined are exactly
 * `next`, and a marked run neither starts nor ends with space.
 */
export function changedSegments(previous: string, next: string): Segment[] {
  const shortest = Math.min(previous.length, next.length);
  let start = 0;
  while (start < shortest && previous.charCodeAt(start) === next.charCodeAt(start)) start++;
  let end = 0;
  while (end < shortest - start && previous.charCodeAt(previous.length - 1 - end) === next.charCodeAt(next.length - 1 - end)) end++;
  // Grow the region to whole words, and never leave half a surrogate pair outside it.
  for (let step = 0; start > 0 && step < MAX_WORD_CHARACTERS && !SPACE.test(next[start - 1]); step++) start--;
  if (start > 0 && isLowSurrogate(next, start)) start--;
  for (let step = 0; end > 0 && step < MAX_WORD_CHARACTERS && !SPACE.test(next[next.length - end]); step++) end--;
  if (end > 0 && isLowSurrogate(next, next.length - end)) end--;
  const runs: Segment[] = [
    { text: next.slice(0, start), changed: false },
    ...compareRegion(previous.slice(start, previous.length - end), next.slice(start, next.length - end)),
    { text: next.slice(next.length - end), changed: false },
  ];
  return merge(merge(runs).flatMap(withoutOuterSpace));
}
