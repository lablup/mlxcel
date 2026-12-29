// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { createContext, lazy, memo, Suspense, useContext, useMemo, type ComponentType, type ReactNode } from 'react';
import { Button, Link, Markdown, useButtonFeedback, type MarkdownComponents } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
// Plain code stands in for a highlighter that fails to arrive; thrown, the failure would take the place of the whole chat.
const HighlightedCode = lazy<ComponentType<{ code: string; language: string }>>(() => import('./code-highlight').catch(() => ({ default: ({ code }) => <code>{code}</code> })));
const MAX_MARKDOWN_CHARS = 65_536;
/** Weights of lines, see lineWeight. */
const MAX_WEIGHT = 4096;
/** Of one line in a table. A browser lays a table out by columns times rows, and thousands of both end the tab. */
const MAX_CELLS = 512;
const PART_CHARS = 1024;
const LINE_CHARS = 16;
/** The part of a long text that is drawn, never ending in half a surrogate pair. Used by: SafeMarkdown, DenoisingText. */
export function drawnText(text: string): string {
  if (text.length <= MAX_MARKDOWN_CHARS) return text;
  const code = text.charCodeAt(MAX_MARKDOWN_CHARS - 1);
  return text.slice(0, code >= 0xd800 && code <= 0xdbff ? MAX_MARKDOWN_CHARS - 1 : MAX_MARKDOWN_CHARS);
}

const OPENS_BLOCK = /\s*(?:>|(?:[-*+]|\d+[.)]|\[[ xX]\])(?=\s))/y;
const RULE = /^\s*(?:(?:-\s*){3,}|(?:\*\s*){3,})$/;
/** What a line costs to lay out: 1, or the lists and quotes it opens (`- - - a` opens three), and more for each past the eighth, as depth costs too. */
function lineWeight(line: string): number {
  if (RULE.test(line)) return 1;
  let opened = 0;
  OPENS_BLOCK.lastIndex = 0;
  while (OPENS_BLOCK.test(line)) opened++;
  return Math.max(1, opened * Math.ceil(opened / 8));
}
// Every line the parser can read as the one under a table's header, also in a list or a quote.
const isTableRule = (line: string): boolean => line.includes('|') && line.includes('-') && /^[-+*>|:.)\d\s]+$/.test(line);

/** The lines of an answer that are drawn. The bounds are on what the browser has to lay out, so that no answer, however malformed, stops the page. */
function drawnLines(text: string): { lines: string[]; truncated: boolean } {
  const lines = drawnText(text).split('\n');
  let weight = 0;
  let table = false;
  const end = lines.findIndex((line, index) => {
    weight += lineWeight(line);
    table ||= index + 1 < lines.length && isTableRule(lines[index + 1]);
    return weight > MAX_WEIGHT || (table && line.split('|').length > MAX_CELLS);
  });
  return end === -1 ? { lines, truncated: text.length > MAX_MARKDOWN_CHARS } : { lines: lines.slice(0, end), truncated: true };
}

/** Code between fences on one line. The parser reads the first as an open fence, and the rest of the answer as its code. */
const ONE_LINE_CODE = /^([ \t]*(?:(?:>|[-*+]|\d{1,9}[.)])[ \t]+)*)(`{3,})([^`]+)\2(?!`)/;
const FENCE = /^( *(?:(?:[-*+]|\d{1,9}[.)]) +)?)(`{3,}|~{3,})/;
const LIST_ITEM = /^ *(?:[-*+]|\d{1,9}[.)])(?:\s|$)/;
/** A line that can still belong to the list, or the indented content, above the blank line before it. */
const CONTINUES = /^(?:\s|[-*+](?:\s|$)|\d{1,9}(?:[.)]|$))/;
const LINK_DEFINITION = /^ {0,3}\[[^\]^](?:\\.|[^\]\\])*\]:/;

/**
 * Cuts an answer into parts that are parsed and drawn on their own: text is only ever appended, so a
 * streamed answer redraws its last part and leaves the others alone. A cut stands at a blank line where a
 * new block starts, never inside a fence or a list, and a part is at least PART_CHARS long. Link
 * definitions apply to the whole text, so a text with one stays whole. `open` is the code after a fence
 * that is not closed. As the parser reads them, a fence and its end stand at most three spaces in, counted
 * from the content of the list they are in.
 */
export function markdownParts(text: readonly string[]): { parts: string[]; open: string | null } {
  const lines = [...text];
  const starts = [0];
  let size = 0;
  let blank = false;
  let list = false;
  let fence: { mark: string; end: number; line: number } | null = null;
  let whole = false;
  text.forEach((source, index) => {
    let line = source;
    if (fence) {
      const mark = line.trim();
      if (mark.length >= fence.mark.length && mark === fence.mark[0].repeat(mark.length) && line.indexOf(mark) <= fence.end) fence = null;
    } else if (line.trim() === '') blank = true;
    else {
      if (blank && !CONTINUES.test(line)) {
        list = false;
        if (size >= PART_CHARS) { starts.push(index); size = 0; }
      }
      blank = false;
      lines[index] = line = line.replace(ONE_LINE_CODE, '$1`$3`');
      list ||= LIST_ITEM.test(line);
      whole ||= LINK_DEFINITION.test(line);
      const [, before, mark] = FENCE.exec(line) ?? [];
      if (mark !== undefined && (list || before.length <= 3)) fence = { mark, end: (list ? before.length : 0) + 3, line: index };
    }
    size += line.length + 1;
  });
  const open = fence as { line: number } | null;
  return {
    parts: whole ? [lines.join('\n')] : starts.map((start, index) => lines.slice(start, starts[index + 1]).join('\n')),
    open: open === null ? null : lines.slice(open.line + 1).join('\n'),
  };
}

/** How many characters the next token makes the Markdown draw again: the last part, without the plain text of an open fence. A short line costs as much as LINE_CHARS. */
export function redrawnLength(text: string): number {
  const { parts, open } = markdownParts(drawnLines(text).lines);
  const last = parts[parts.length - 1];
  const redrawn = last.slice(0, last.length - (open?.length ?? 0));
  return redrawn.split('\n').reduce((sum, line) => sum + Math.max(line.length + 1, LINE_CHARS * lineWeight(line)), -1);
}

// ui-common's Markdown parses the answer; the parts that carry this WebUI's policy are its own.
// Raw HTML stays text (the parser does not produce HTML), images never load, and only credential-free
// HTTP(S) links are anchors. Code blocks are the product's, so CodeBlock, which writes a <style>
// element the served CSP refuses, never renders. ui-common's streaming mode stays off: it fades
// text in by chunk, and the transcript already states that an answer is arriving.
const CodeBlock = memo(function CodeBlock({ code, language, complete, locale }: { code: string; language: string; complete: boolean; locale: Locale }) {
  // The button reports the copy in its own icon slot and announces it once (design-system.md#buttons).
  const { feedback, run } = useButtonFeedback(() => navigator.clipboard.writeText(code));
  return <div className="chat-code-block"><div className="chat-code-toolbar"><span className="chat-code-language">{language || t(locale, 'chat.code.plain')}</span><Button tone="ghost" icon="copy" feedback={feedback} feedbackLabel={t(locale, feedback === 'error' ? 'feedback.error' : 'feedback.success')} onClick={run}>{t(locale, 'chat.code.copy')}</Button></div><pre>{complete ? <Suspense fallback={<code>{code}</code>}><HighlightedCode code={code} language={language} /></Suspense> : <code>{code}</code>}</pre></div>;
});

// The parser strips the indentation of a fence in a list, so code is compared without white space.
const compact = (code: string): string => code.replace(/\s+/g, '');
/** `open` is the unfinished code of this part's last fence, compact, or null: it stays plain until its fence closes. */
interface Drawing { readonly open: string | null; readonly locale: Locale }
const DrawingContext = createContext<Drawing>({ open: null, locale: 'en' });

function Fence({ code, language }: { code: string; language?: string }) {
  const { open, locale } = useContext(DrawingContext);
  return <CodeBlock code={code} language={(language ?? '').slice(0, 40)} complete={open === null || open !== compact(code)} locale={locale} />;
}
function SafeLink({ href, children }: { href: string; children: ReactNode }) {
  let safe: string | undefined;
  try {
    const url = new URL(href);
    if (/^https?:$/.test(url.protocol) && !url.username && !url.password) safe = url.href;
  } catch { /* Unsafe, relative and malformed links remain inert text. */ }
  return safe ? <Link href={safe} target="_blank" rel="noopener noreferrer">{children}</Link> : <span>{children}</span>;
}

const COMPONENTS: MarkdownComponents = {
  code: Fence,
  link: SafeLink,
  image: ({ alt }) => <span>[Image omitted: {alt || 'image'}]</span>,
  // An answer's headings are not the page's: they draw as strong paragraphs, outside its outline.
  heading: ({ children }) => <p className="chat-markdown-heading" dir="auto"><strong>{children}</strong></p>,
  paragraph: ({ children }) => <p dir="auto">{children}</p>,
};

const Part = memo(function Part({ text, open, locale }: { text: string; open: string | null; locale: Locale }) {
  const drawing = useMemo(() => ({ open: open === null ? null : compact(open), locale }), [open, locale]);
  return <DrawingContext value={drawing}><Markdown components={COMPONENTS}>{text}</Markdown></DrawingContext>;
});

export const SafeMarkdown = memo(function SafeMarkdown({ text, streaming = false, locale }: { text: string; streaming?: boolean; locale: Locale }) {
  const { lines, truncated } = drawnLines(text);
  const { parts, open } = markdownParts(lines);
  return (
    <div className="chat-markdown">
      {parts.map((part, index) => <Part key={index} text={part} open={index === parts.length - 1 && (streaming || truncated) ? open : null} locale={locale} />)}
      {truncated && <p className="chat-markdown-note">{t(locale, 'chat.markdown.truncated')}</p>}
    </div>
  );
});
