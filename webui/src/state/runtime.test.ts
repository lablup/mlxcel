// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest';
import type { CatalogEntry, MeasuredValue, ModelLifecycleState, RuntimeSnapshot, WebUiSnapshot } from '../api/types';
import { model, snapshot } from '../features/models/test-fixtures';
import { appendRuntimeHistory } from './observation';
import { initialSnapshot, reduceWebUiSnapshot } from './reducer';
import { METRICS_DISABLED, SLOTS_DISABLED, currentTokensPerSecond, isLoadedState, runtimeObservation } from './runtime';

function entry(id: string, name: string, state: ModelLifecycleState): CatalogEntry {
  const base = model();
  return { ...base, identity: { ...base.identity, id, display_name: name }, lifecycle: { ...base.lifecycle, state } };
}

const measured = (value: number | null, reason: string | null = null): MeasuredValue => ({ value, unit: 'tokens', scope: 'model', measured_at: value === null ? null : '2026-11-29T00:00:00Z', reason });

function runtime(modelId: string, sequence: number, counters: Record<string, number | null>, slots: Partial<RuntimeSnapshot['slots']> = {}, reason: string | null = null): RuntimeSnapshot {
  return {
    schema_version: 'webui.ui-api.v1', server_instance_id: 'srv', model_id: modelId, revision: 1, snapshot_sequence: sequence,
    measurements: Object.fromEntries(Object.entries(counters).map(([name, value]) => [name, measured(value, value === null ? reason : null)])),
    settings: {} as RuntimeSnapshot['settings'],
    slots: { available: true, reason: null, measured_at: null, configured_parallelism: 1, effective_parallelism: 1, request_context_tokens: null, shared_pool_context_tokens: null, items: [], ...slots },
  };
}

function running(selectedModelId: string | null = null): WebUiSnapshot {
  return { ...snapshot(), auth: { status: 'authenticated', tokenPresent: true }, catalogSequence: 1, catalog: [entry('mdl_a', 'alpha', 'ready'), entry('mdl_b', 'bravo', 'unloaded')], selectedModelId, runtimes: new Map(), runtimeHistory: [] };
}

describe('shared runtime source', () => {
  it('counts only states that hold a worker as loaded', () => {
    expect(['ready', 'loading', 'draining', 'unloading'].every((state) => isLoadedState(state as ModelLifecycleState))).toBe(true);
    expect(isLoadedState('failed')).toBe(false);
    expect(isLoadedState('unloaded')).toBe(false);
  });

  it('is empty when nothing is selected and nothing runs', () => {
    const idle = { ...running(), catalog: [entry('mdl_b', 'bravo', 'unloaded')] };
    expect(runtimeObservation(idle)).toMatchObject({ modelId: null, selected: false, running: false, runtime: undefined, history: [], tokensPerSecond: null, busy: false, blockers: [] });
  });

  it('flags a chosen model as selected and the automatic one as not, and says whether it runs', () => {
    expect(runtimeObservation(running())).toMatchObject({ modelId: 'mdl_a', selected: false, running: true });
    expect(runtimeObservation(running('mdl_a'))).toMatchObject({ modelId: 'mdl_a', selected: true, running: true });
    expect(runtimeObservation(running('mdl_b'))).toMatchObject({ modelId: 'mdl_b', selected: true, running: false });
  });

  it('computes once per snapshot object', () => {
    const state = running();
    expect(runtimeObservation(state)).toBe(runtimeObservation(state));
    expect(runtimeObservation({ ...state })).not.toBe(runtimeObservation(state));
  });

  it('reports the endpoints that are off and whether a slot is decoding', () => {
    const slot = { id: 0, processing: true } as RuntimeSnapshot['slots']['items'][number];
    const off = runtime('mdl_a', 1, { decode_tokens_total: null }, { available: false, reason: SLOTS_DISABLED, items: [slot] }, METRICS_DISABLED);
    const state = { ...running(), runtimes: new Map([['mdl_a', off]]), runtimeHistory: [{ receivedAt: 1, runtime: off }] };
    expect(runtimeObservation(state).blockers).toEqual(['metrics-disabled', 'slots-disabled']);
    const busy = runtime('mdl_a', 2, {}, { items: [slot] });
    expect(runtimeObservation({ ...state, runtimes: new Map([['mdl_a', busy]]) })).toMatchObject({ blockers: [], busy: true });
  });

  it('falls back to the route-reported generation time when decode time is not published', () => {
    const history = [
      { receivedAt: 1, runtime: runtime('mdl_a', 1, { completion_tokens_total: 10, generation_time_ms_total: 1_000 }) },
      { receivedAt: 2, runtime: runtime('mdl_a', 2, { completion_tokens_total: 70, generation_time_ms_total: 3_000 }) },
    ];
    expect(currentTokensPerSecond(history)).toBe(30);
    expect(currentTokensPerSecond(history.slice(1))).toBeNull();
  });

  it('records samples of the automatically observed model, and only of that model, without selecting it', () => {
    let state: WebUiSnapshot = { ...running(), serverInstanceId: 'srv' };
    state = reduceWebUiSnapshot(state, { type: 'runtime', runtime: runtime('mdl_a', 1, { decode_tokens_total: 0, decode_time_us_total: 0 }), sequence: 1, now: 10_000 });
    state = reduceWebUiSnapshot(state, { type: 'runtime', runtime: runtime('mdl_b', 2, { decode_tokens_total: 5, decode_time_us_total: 5 }), sequence: 2, now: 12_000 });
    state = reduceWebUiSnapshot(state, { type: 'runtime', runtime: runtime('mdl_a', 3, { decode_tokens_total: 50, decode_time_us_total: 1_000_000 }), sequence: 3, now: 14_000 });
    expect(state.selectedModelId).toBeNull();
    expect(state.runtimeHistory.map((sample) => sample.runtime.model_id)).toEqual(['mdl_a', 'mdl_a']);
    expect(runtimeObservation(state).tokensPerSecond).toBe(50);
  });

  it('keeps only the observed model samples when the history holds another model', () => {
    const stale = appendRuntimeHistory([], runtime('mdl_b', 1, { decode_tokens_total: 1 }), 1);
    const state = { ...running(), runtimeHistory: [...stale, ...appendRuntimeHistory([], runtime('mdl_a', 2, { decode_tokens_total: 1 }), 2)] };
    expect(runtimeObservation(state).history.map((sample) => sample.runtime.model_id)).toEqual(['mdl_a']);
    expect(runtimeObservation({ ...initialSnapshot(), runtimeHistory: stale }).history).toEqual([]);
  });
});
