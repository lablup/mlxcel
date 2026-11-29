// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { consumeDetailRequest, requestDetail, useDetailRequest } from './detail-request';

function Token(): React.JSX.Element {
  return React.createElement('output', null, String(useDetailRequest()));
}

let host: HTMLDivElement;
beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  host = document.createElement('div');
  document.body.append(host);
});
afterEach(() => {
  host.remove();
  vi.unstubAllGlobals();
});

describe('detail request', () => {
  it('tells subscribers when a pending request is consumed', () => {
    const root = createRoot(host);
    act(() => root.render(React.createElement(Token)));
    expect(host.textContent).toBe('0');
    act(() => requestDetail());
    expect(host.textContent).not.toBe('0');
    let consumed = false;
    act(() => { consumed = consumeDetailRequest(); });
    expect(consumed).toBe(true);
    expect(host.textContent).toBe('0');
    // Nothing pending: consuming again reports nothing and changes nothing.
    expect(consumeDetailRequest()).toBe(false);
    act(() => root.unmount());
  });
});
