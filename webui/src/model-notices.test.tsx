// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CatalogEntry, ModelLifecycleState, WebUiSnapshot } from './api/types';
import { clearNotices, useNotices } from './design-system/notices';
import { model, snapshot } from './features/models/test-fixtures';
import { useModelStartNotices } from './model-notices';
import { initialSnapshot } from './state/reducer';

let host: HTMLDivElement;
let root: Root;
const openModels = vi.fn();
beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); host = document.createElement('div'); document.body.append(host); root = createRoot(host); openModels.mockReset(); });
afterEach(() => { act(() => root.unmount()); host.remove(); clearNotices(); vi.unstubAllGlobals(); });

function entry(id: string, name: string, state: ModelLifecycleState): CatalogEntry {
  const base = model();
  return { ...base, identity: { ...base.identity, id, display_name: name }, lifecycle: { ...base.lifecycle, state } };
}
const signedIn = (catalog: CatalogEntry[]): WebUiSnapshot => ({ ...snapshot(), auth: { status: 'authenticated', tokenPresent: true }, catalogSequence: 1, catalog });
let seen: ReturnType<typeof useNotices> = [];
function Probe(props: { snapshot: WebUiSnapshot; locale?: 'en' | 'ko' }): null {
  useModelStartNotices(props.locale ?? 'en', props.snapshot, openModels);
  seen = useNotices();
  return null;
}
const render = (next: WebUiSnapshot, locale?: 'en' | 'ko'): void => { act(() => root.render(<Probe snapshot={next} locale={locale} />)); };

describe('model start notices', () => {
  it('posts nothing for models that were already running when the catalog was first read', () => {
    render(signedIn([entry('a', 'alpha', 'ready'), entry('b', 'beta', 'unloaded')]));
    expect(seen).toEqual([]);
  });

  it('is one entry per starting model, updated in place when it runs', () => {
    render(signedIn([entry('a', 'alpha', 'unloaded')]));
    render(signedIn([entry('a', 'alpha', 'loading')]));
    expect(seen).toEqual([{ key: 'model-start:a', title: 'Preparing alpha', progress: 'indeterminate' }]);
    render(signedIn([entry('a', 'alpha', 'loading')]));
    expect(seen).toHaveLength(1);
    render(signedIn([entry('a', 'alpha', 'ready')]));
    expect(seen).toEqual([{ key: 'model-start:a', title: 'alpha is running', tone: 'success', duration: 6 }]);
    // Settled: a later snapshot with the same state posts nothing again.
    act(() => clearNotices());
    render(signedIn([entry('a', 'alpha', 'ready'), entry('b', 'beta', 'unloaded')]));
    expect(seen).toEqual([]);
  });

  it('does not re-post an unchanged Preparing notice on later catalog updates', () => {
    render(signedIn([entry('a', 'alpha', 'unloaded')]));
    render(signedIn([entry('a', 'alpha', 'loading')]));
    const first = seen;
    render(signedIn([entry('a', 'alpha', 'loading'), entry('b', 'beta', 'unloaded')]));
    expect(seen).toBe(first);
    // A changed title (renamed model) is a real change and is posted.
    render(signedIn([entry('a', 'alpha two', 'loading')]));
    expect(seen).toEqual([{ key: 'model-start:a', title: 'Preparing alpha two', progress: 'indeterminate' }]);
  });

  it('keeps a failed start until dismissed, with the way to Models, in the appearance locale', () => {
    render(signedIn([entry('a', '알파', 'loading')]), 'ko');
    expect(seen[0]?.title).toBe('알파 준비 중');
    render(signedIn([entry('a', '알파', 'failed')]), 'ko');
    expect(seen).toHaveLength(1);
    expect(seen[0]).toMatchObject({ key: 'model-start:a', title: '알파 시작 실패', tone: 'error', action: { label: '모델 열기' } });
    expect(seen[0]?.duration).toBeUndefined();
    seen[0]?.action?.onAction();
    expect(openModels).toHaveBeenCalledOnce();
  });

  it('drops the entry when a start is abandoned, the model leaves the catalog, or the session ends', () => {
    render(signedIn([entry('a', 'alpha', 'loading'), entry('b', 'beta', 'loading'), entry('c', 'gamma', 'loading')]));
    expect(seen.map((notice) => notice.key)).toEqual(['model-start:a', 'model-start:b', 'model-start:c']);
    render(signedIn([entry('a', 'alpha', 'unloaded'), entry('c', 'gamma', 'loading')]));
    expect(seen.map((notice) => notice.key)).toEqual(['model-start:c']);
    render(initialSnapshot());
    expect(seen).toEqual([]);
  });
});
