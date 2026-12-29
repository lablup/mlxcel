// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { createContext, lazy, memo, Suspense, useContext, useMemo, type ReactNode } from 'react';
import { Button, Link, Markdown, useButtonFeedback, type MarkdownComponents } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
const HighlightedCode = lazy(() => import('./code-highlight'));
const MAX_MARKDOWN_CHARS = 65_536;
const MAX_LINES = 4096;
const PART_CHARS = 1024;
/** The part of a long text that is drawn, never ending in half a surrogate pair. Used by: SafeMarkdown, DenoisingText. */
export function drawnText(text: string): string {
  if (text.length <= MAX_MARKDOWN_CHARS) return text;
  const code = text.charCodeAt(MAX_MARKDOWN_CHARS - 1);
  return text.slice(0, code >= 0xd800 && code <= 0xdbff ? MAX_MARKDOWN_CHARS - 1 : MAX_MARKDOWN_CHARS);
}

const FENCE = /^\s*(?:(?:[-*+]|\d{1,9}[.)])\s+)?(`{3,}(?=[^`]*$)|~{3,})/;
/** A line that can still belong to the list, or the indented content, above the blank line before it. */
const CONTINUES = /^(?:\s|[-*+](?:\s|$)|\d{1,9}(?:[.)]|$))/;
const LINK_DEFINITION = /^ {0,3}\[[^\]^][^\]]*\]:/;

/**
 * Cuts an answer into parts that are parsed and drawn on their own: text is only ever appended, so a
 * streamed answer redraws its last part and leaves the others alone. A cut stands at a blank line where a
 * new block starts, never inside a fence or a list, and a part is at least PART_CHARS long. Link
 * definitions apply to the whole text, so a text with one stays whole. `open` is the code after a fence
 * that is not closed.
 */
export function markdownParts(lines: readonly string[]): { parts: string[]; open: string | null } {
  const starts = [0];
  let size = 0;
  let blank = false;
  let fence: { mark: string; line: number } | null = null;
  let whole = false;
  lines.forEach((line, index) => {
    if (fence) {
      const mark = line.trim();
      if (mark.length >= fence.mark.length && mark === fence.mark[0].repeat(mark.length)) fence = null;
    } else if (line.trim() === '') blank = true;
    else {
      if (blank && size >= PART_CHARS && !CONTINUES.test(line)) { starts.push(index); size = 0; }
      blank = false;
      whole ||= LINK_DEFINITION.test(line);
      const mark = FENCE.exec(line)?.[1];
      if (mark !== undefined) fence = { mark, line: index };
    }
    size += line.length + 1;
  });
  const open = fence as { line: number } | null;
  return {
    parts: whole ? [lines.join('\n')] : starts.map((start, index) => lines.slice(start, starts[index + 1]).join('\n')),
    open: open === null ? null : lines.slice(open.line + 1).join('\n'),
  };
}

/** How many characters the next token makes the Markdown draw again: the last part, without the plain text of an open fence. */
export function redrawnLength(text: string): number {
  const { parts, open } = markdownParts(drawnText(text).split('\n').slice(0, MAX_LINES));
  return parts[parts.length - 1].length - (open?.length ?? 0);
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

/** `open` is the unfinished code of this part's last fence, or null: it stays plain until its fence closes. */
interface Drawing { readonly open: string | null; readonly locale: Locale }
const DrawingContext = createContext<Drawing>({ open: null, locale: 'en' });
const compact = (code: string): string => code.replace(/\s+/g, '');

function Fence({ code, language }: { code: string; language?: string }) {
  const { open, locale } = useContext(DrawingContext);
  // The parser strips the indentation of a fence in a list, so the two are compared without white space.
  return <CodeBlock code={code} language={(language ?? '').slice(0, 40)} complete={open === null || compact(open) !== compact(code)} locale={locale} />;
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
  const drawing = useMemo(() => ({ open, locale }), [open, locale]);
  return <DrawingContext value={drawing}><Markdown components={COMPONENTS}>{text}</Markdown></DrawingContext>;
});

export const SafeMarkdown = memo(function SafeMarkdown({ text, streaming = false, locale }: { text: string; streaming?: boolean; locale: Locale }) {
  // Both bounds are on what is drawn: characters, and lines, which bound the number of blocks.
  const lines = drawnText(text).split('\n');
  const truncated = text.length > MAX_MARKDOWN_CHARS || lines.length > MAX_LINES;
  const { parts, open } = markdownParts(lines.slice(0, MAX_LINES));
  return (
    <div className="chat-markdown">
      {parts.map((part, index) => <Part key={index} text={part} open={index === parts.length - 1 && (streaming || truncated) ? open : null} locale={locale} />)}
      {truncated && <p className="chat-markdown-note">{t(locale, 'chat.markdown.truncated')}</p>}
    </div>
  );
});
