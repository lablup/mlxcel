// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The app's notification entries: one small store, read by the toast stack (common-toasts.tsx,
// fetched the first time an entry exists). A long operation is one entry updated in place under
// its key, beside its status-bar item; nothing renders a floating progress card of its own.
// No package import: this module is part of the first bundle.
import { useSyncExternalStore } from 'react';

export type NoticeTone = 'info' | 'success' | 'warning' | 'error';

export interface Notice {
  /** Stable identity: posting the same key again updates the entry in place. */
  readonly key: string;
  readonly title: string;
  readonly body?: string;
  readonly tone?: NoticeTone;
  /** A percentage (0-100), or `indeterminate` for a task with no measurable progress yet. */
  readonly progress?: number | 'indeterminate';
  /** Seconds until the entry closes itself; omitted or null keeps it until dismissed. */
  readonly duration?: number | null;
  readonly action?: { readonly label: string; readonly onAction: () => void };
}

let notices: ReadonlyArray<Notice> = [];
const listeners = new Set<() => void>();
const emit = (next: ReadonlyArray<Notice>): void => {
  notices = next;
  for (const listener of listeners) listener();
};

/** Adds an entry, or replaces the one with the same key where it stands (oldest first). */
export function notify(notice: Notice): void {
  emit(notices.some((item) => item.key === notice.key) ? notices.map((item) => (item.key === notice.key ? notice : item)) : [...notices, notice]);
}

export function dismissNotice(key: string): void {
  if (notices.some((item) => item.key === key)) emit(notices.filter((item) => item.key !== key));
}

export function clearNotices(): void {
  if (notices.length > 0) emit([]);
}

const subscribe = (listener: () => void): (() => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};
const read = (): ReadonlyArray<Notice> => notices;

export function useNotices(): ReadonlyArray<Notice> {
  return useSyncExternalStore(subscribe, read, read);
}
