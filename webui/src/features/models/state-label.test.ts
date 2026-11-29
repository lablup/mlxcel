// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest';
import { stateLabel } from './state-label';

describe('stateLabel', () => {
  it('names lifecycle states in the Run / Stop words, never Load or Unload', () => {
    const states = ['unloaded', 'loading', 'ready', 'draining', 'unloading', 'failed'] as const;
    expect(states.map((state) => stateLabel('en', state))).toEqual(['Stopped', 'Preparing', 'Running', 'Draining', 'Stopping', 'Failed']);
    for (const locale of ['en', 'ko'] as const)
      for (const state of states) expect(stateLabel(locale, state)).not.toMatch(/load|로드/i);
    expect(stateLabel('ko', 'unloaded')).toBe('중지됨');
    expect(stateLabel('ko', 'unloading')).toBe('중지 중');
    expect(stateLabel('ko', 'ready')).toBe('실행 중');
  });
});
