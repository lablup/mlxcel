// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { createContext, lazy, memo, Suspense, useContext, type ReactNode } from 'react';
import { Button, useButtonFeedback, Markdown, type MarkdownComponents } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
const HighlightedCode = lazy(() => import('./code-highlight'));
const MAX_MARKDOWN_CHARS = 65_536;
const MAX_LINES = 4096;
/** The part of a long text that is drawn, never ending in half a surrogate pair. Used by: SafeMarkdown, DenoisingText. */
export function drawnText(text: string): string {
  if (text.length <= MAX_MARKDOWN_CHARS) return text;
  const code = text.charCodeAt(MAX_MARKDOWN_CHARS - 1);
  return text.slice(0, code >= 0xd800 && code <= 0xdbff ? MAX_MARKDOWN_CHARS - 1 : MAX_MARKDOWN_CHARS);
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

interface Drawing { readonly text: string; readonly streaming: boolean; readonly truncated: boolean; readonly locale: Locale }
const DrawingContext = createContext<Drawing>({ text: '', streaming: false, truncated: false, locale: 'en' });

function Fence({ code, language }: { code: string; language?: string }) {
  const { text, streaming, truncated, locale } = useContext(DrawingContext);
  // A fence the text still ends inside may not be closed yet; it is highlighted once it is.
  const complete = !truncated && (!streaming || !text.trimEnd().endsWith(code.trimEnd()));
  return <CodeBlock code={code} language={(language ?? '').slice(0, 40)} complete={complete} locale={locale} />;
}
function SafeLink({ href, children }: { href: string; children: ReactNode }) {
  let safe: string | undefined;
  try {
    const url = new URL(href);
    if (/^https?:$/.test(url.protocol) && !url.username && !url.password) safe = url.href;
  } catch { /* Unsafe, relative and malformed links remain inert text. */ }
  return safe ? <a href={safe} target="_blank" rel="noopener noreferrer">{children}</a> : <span>{children}</span>;
}

const COMPONENTS: MarkdownComponents = {
  code: Fence,
  link: SafeLink,
  image: ({ alt }) => <span>[Image omitted: {alt || 'image'}]</span>,
  // An answer's headings are not the page's: they draw as strong paragraphs, outside its outline.
  heading: ({ children }) => <p className="chat-markdown-heading" dir="auto"><strong>{children}</strong></p>,
  paragraph: ({ children }) => <p dir="auto">{children}</p>,
};

export const SafeMarkdown = memo(function SafeMarkdown({ text, streaming = false, locale }: { text: string; streaming?: boolean; locale: Locale }) {
  // Both bounds are on what is drawn: characters, and lines, which bound the number of blocks.
  const lines = drawnText(text).split('\n');
  const truncated = text.length > MAX_MARKDOWN_CHARS || lines.length > MAX_LINES;
  const drawn = lines.slice(0, MAX_LINES).join('\n');
  return (
    <div className="chat-markdown">
      <DrawingContext value={{ text: drawn, streaming, truncated, locale }}>
        <Markdown components={COMPONENTS} density="compact">{drawn}</Markdown>
      </DrawingContext>
      {truncated && <p className="chat-markdown-note">{t(locale, 'chat.markdown.truncated')}</p>}
    </div>
  );
});
