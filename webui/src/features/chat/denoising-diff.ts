// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// Which characters of a denoising snapshot are new since the previous one. The server sends whole
// snapshots, so the difference is computed here (docs/webui/chat.md#denoising-previews).

export interface Segment { readonly text: string; readonly changed: boolean }

/** Work bounds per snapshot. A larger difference is one changed run, without a comparison inside it. */
const MAX_COMPARED_CHARACTERS = 8_192;
const MAX_COMPARED_CELLS = 250_000;
/** How far the changed region grows to reach whitespace, so words are compared whole. */
const MAX_WORD_CHARACTERS = 64;

// Firefox 114 to 124, which the build targets, have no Segmenter. This module loads with Chat, so
// it must not throw there: code points stand in, and only a joined emoji or accent can be cut.
const graphemeSegmenter = 'Segmenter' in Intl ? new Intl.Segmenter(undefined, { granularity: 'grapheme' }) : null;
const graphemes = (text: string): string[] => graphemeSegmenter === null ? Array.from(text) : Array.from(graphemeSegmenter.segment(text), (item) => item.segment);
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

/** Longest common subsequence over units; a word replaced by one other word is compared by character. Null when it would cost too much. */
function compareRegion(previous: string, next: string): Segment[] | null {
  if (!next) return [];
  if (!previous) return [{ text: next, changed: true }];
  if (previous.length + next.length > MAX_COMPARED_CHARACTERS) return null;
  const before = units(previous);
  const after = units(next);
  const width = after.length + 1;
  if ((before.length + 1) * width > MAX_COMPARED_CELLS) return null;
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

/** The grapheme of `text` that holds position `index`, found in a short window around it. */
function graphemeAt(text: string, index: number): readonly [start: number, end: number] {
  let start = Math.max(0, index - MAX_WORD_CHARACTERS);
  for (const { length } of graphemes(text.slice(start, index + MAX_WORD_CHARACTERS))) {
    if (start + length > index) return [start, start + length];
    start += length;
  }
  return [index, index];
}
/** The lengths of the unchanged start and end of `next`, shortened so that neither cuts a grapheme. */
function wholeGraphemes(next: string, start: number, end: number): readonly [start: number, end: number] {
  const stop = next.length - end;
  const [from, to] = graphemeAt(next, stop);
  return [graphemeAt(next, start)[0], from === stop ? end : next.length - to];
}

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
  // Compare whole words: grow the region to the nearest space on both sides.
  let wordStart = start;
  let wordEnd = end;
  for (let step = 0; wordStart > 0 && step < MAX_WORD_CHARACTERS && !SPACE.test(next[wordStart - 1]); step++) wordStart--;
  for (let step = 0; wordEnd > 0 && step < MAX_WORD_CHARACTERS && !SPACE.test(next[next.length - wordEnd]); step++) wordEnd--;
  [wordStart, wordEnd] = wholeGraphemes(next, wordStart, wordEnd);
  let region = compareRegion(previous.slice(wordStart, previous.length - wordEnd), next.slice(wordStart, next.length - wordEnd));
  if (region === null) {
    // Too much to compare: one changed run, without the unchanged text it was grown by.
    [wordStart, wordEnd] = wholeGraphemes(next, start, end);
    region = [{ text: next.slice(wordStart, next.length - wordEnd), changed: true }];
  }
  const runs: Segment[] = [
    { text: next.slice(0, wordStart), changed: false },
    ...region,
    { text: next.slice(next.length - wordEnd), changed: false },
  ];
  return merge(merge(runs).flatMap(withoutOuterSpace));
}

/** Where a block may end: its first line break after this many characters. */
const BLOCK_CHARACTERS = 1_024;

/**
 * The runs cut into blocks of whole lines, whose text joined is the text of the runs. A snapshot
 * replaces the whole text, and a browser lays out a whole block again when anything in it changes:
 * drawn as one, a long draft in Hebrew or Japanese took longer to lay out than the time between two
 * snapshots. Blocks are counted from the start, so the text already settled keeps its blocks.
 */
export function lineBlocks(runs: readonly Segment[]): Segment[][] {
  const blocks: Segment[][] = [];
  let block: Segment[] = [];
  let length = 0;
  for (const { text, changed } of runs) {
    let start = 0;
    while (start < text.length) {
      const lineEnd = text.indexOf('\n', start + Math.max(0, BLOCK_CHARACTERS - length));
      const stop = lineEnd === -1 ? text.length : lineEnd + 1;
      block.push({ text: text.slice(start, stop), changed });
      length += stop - start;
      start = stop;
      if (lineEnd !== -1) { blocks.push(block); block = []; length = 0; }
    }
  }
  if (block.length > 0) blocks.push(block);
  return blocks;
}
