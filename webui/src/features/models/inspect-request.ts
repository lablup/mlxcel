// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { useSyncExternalStore } from 'react';

// A request from outside the Models screen (a toolbar chip, the command palette) to open the
// selected model's detail dialog. The dialog opens only on an explicit request (this one, a row's
// Inspect or a row activation), so arriving at Models with a remembered selection does not cover
// the list.
let request = 0;
let counter = 0;
const listeners = new Set<() => void>();
function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function requestInspector(): void {
  counter += 1;
  request = counter;
  for (const listener of listeners) listener();
}
/** The pending request token, 0 when none; changes on every new request. */
export function useInspectorRequest(): number {
  return useSyncExternalStore(subscribe, () => request);
}
/** Clears the pending request and reports whether there was one; subscribers see the token return to 0. */
export function consumeInspectorRequest(): boolean {
  if (request === 0) return false;
  request = 0;
  for (const listener of listeners) listener();
  return true;
}
