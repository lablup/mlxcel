// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { Markdown as CommonMarkdown, type MarkdownComponents } from '@lablup/ui-common/Markdown';

export type { MarkdownComponents };

// Markdown gives its root role="document" and lets no prop change it. A message is part of the
// conversation, not a document of its own that a screen reader should enter, so the role goes.
const plainRoot = (element: HTMLElement | null): void => element?.removeAttribute('role');

/** ui-common's Markdown as wide as its container. The transcript's policy (links, images, code blocks, bounds) is features/chat/markdown.tsx. */
export function Markdown(props: { children: string; components: MarkdownComponents }): React.JSX.Element {
  return <CommonMarkdown ref={plainRoot} density="compact" contentWidth={0} components={props.components}>{props.children}</CommonMarkdown>;
}
