// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import type { CatalogEntry, MeasuredValue, ModelLifecycleState, RuntimeSnapshot, WebUiSnapshot } from './api/types';
import { t } from './i18n/catalog';
import { paletteModelMatches, PALETTE_MODEL_LIMIT } from './command-palette';
import { model, snapshot } from './features/models/test-fixtures';
import contractText from '../../docs/webui/api.yaml?raw';
import { connectionItems, currentTokensPerSecond, loadedModels, modelSelectionFor, serverModeLabel, shellReachability, shellThroughput } from './provider-surfaces';
import { appendRuntimeHistory } from './state/observation';
import { initialSnapshot, reduceWebUiSnapshot } from './state/reducer';
import { observedModelId, runtimeObservation } from './state/runtime';

function entry(id: string, name: string, state: ModelLifecycleState): CatalogEntry {
  const base = model();
  return { ...base, identity: { ...base.identity, id, display_name: name }, lifecycle: { ...base.lifecycle, state } };
}

function withCatalog(catalog: CatalogEntry[]): WebUiSnapshot {
  return { ...snapshot(), catalog, selectedModelId: null };
}

describe('loadedModels', () => {
  it('keeps only states that hold a worker, ready first, then by display name and id', () => {
    const catalog = [
      entry('mdl_unloaded', 'aardvark', 'unloaded'),
      entry('mdl_failed', 'abacus', 'failed'),
      entry('mdl_draining', 'beta', 'draining'),
      entry('mdl_ready_z', 'zulu', 'ready'),
      entry('mdl_loading', 'alpha', 'loading'),
      entry('mdl_ready_b', 'mike', 'ready'),
      entry('mdl_ready_a', 'mike', 'ready'),
      entry('mdl_unloading', 'charlie', 'unloading'),
    ];
    expect(loadedModels(withCatalog(catalog)).map((item) => item.identity.id)).toEqual([
      'mdl_ready_a', 'mdl_ready_b', 'mdl_ready_z', 'mdl_loading', 'mdl_draining', 'mdl_unloading',
    ]);
  });

  it('ignores the browser selection and is empty when nothing is loaded', () => {
    const catalog = [entry('mdl_a', 'alpha', 'unloaded'), entry('mdl_b', 'beta', 'failed')];
    expect(loadedModels({ ...withCatalog(catalog), selectedModelId: 'mdl_a' })).toEqual([]);
    expect(loadedModels(initialSnapshot())).toEqual([]);
  });

  it('does not reorder the snapshot catalog it reads', () => {
    const catalog = [entry('mdl_b', 'beta', 'ready'), entry('mdl_a', 'alpha', 'ready')];
    const state = withCatalog(catalog);
    loadedModels(state);
    expect(state.catalog.map((item) => item.identity.id)).toEqual(['mdl_b', 'mdl_a']);
  });
});

describe('modelSelectionFor', () => {
  const catalog = [entry('mdl_a', 'alpha', 'ready'), entry('mdl_b', 'beta', 'unloaded')];

  it('selects a model that is still in the catalog, whatever its lifecycle', () => {
    expect(modelSelectionFor(withCatalog(catalog), 'mdl_a')).toBe('mdl_a');
    expect(modelSelectionFor(withCatalog(catalog), 'mdl_b')).toBe('mdl_b');
  });

  it('selects nothing for a model that has left the catalog', () => {
    expect(modelSelectionFor(withCatalog(catalog), 'mdl_gone')).toBeNull();
    expect(modelSelectionFor(initialSnapshot(), 'mdl_a')).toBeNull();
  });

  it('equals the current selection when the selected model is opened again, which callers skip', () => {
    const state = { ...withCatalog(catalog), selectedModelId: 'mdl_a' };
    expect(modelSelectionFor(state, 'mdl_a')).toBe(state.selectedModelId);
    const gone = { ...withCatalog([]), selectedModelId: null };
    expect(modelSelectionFor(gone, 'mdl_a')).toBe(gone.selectedModelId);
  });
});

describe('connection details', () => {
  const value = (locale: 'en' | 'ko', state: WebUiSnapshot, id: string): string | undefined => connectionItems(locale, state)?.find((item) => item.id === id)?.value;

  it('lists mode, version, state, counts and the internal identifiers once each, and nothing before bootstrap', () => {
    expect(connectionItems('en', initialSnapshot())).toBeNull();
    const items = connectionItems('en', { ...snapshot(), lastSequence: 42 }) ?? [];
    expect(items.map((item) => item.id)).toEqual(['mode', 'version', 'phase', 'models', 'operations', 'instance', 'sequence']);
    expect(items.slice(0, 3).map((item) => item.value)).toEqual(['Multi-model, no models', '0.7.0', 'ready']);
    expect(items.at(-1)?.value).toBe('42');
    expect(new Set(items.map((item) => item.label)).size).toBe(items.length);
  });

  it('counts the catalog and the operations once read, and says pending until then', () => {
    const state = snapshot();
    const read = { ...state, catalogSequence: 3, resourceFences: { ...state.resourceFences, operationsSnapshot: 5 } };
    expect(value('en', read, 'models')).toBe(String(state.catalog.length));
    expect(value('en', read, 'operations')).toBe(String(state.operations.size));
    const pending = { ...state, catalogSequence: null, resourceFences: { ...state.resourceFences, operationsSnapshot: null } };
    for (const locale of ['en', 'ko'] as const) for (const id of ['models', 'operations']) expect(value(locale, pending, id)).toBe(t(locale, 'connection.snapshot.pending'));
  });

  it('names every contract server mode in both locales, never by its snake_case identifier', () => {
    const contract = JSON.parse(contractText) as { components: { schemas: { ServerMode: { enum: string[] } } } };
    const modes = contract.components.schemas.ServerMode.enum;
    expect(modes.length).toBeGreaterThan(0);
    const base = snapshot();
    const bootstrap = base.bootstrap;
    if (bootstrap === null) throw new Error('Missing bootstrap fixture');
    for (const locale of ['en', 'ko'] as const) {
      const labels = new Set<string>();
      for (const mode of modes) {
        const state = { ...base, bootstrap: { ...bootstrap, server: { ...bootstrap.server, mode } } } as typeof base;
        const label = value(locale, state, 'mode') ?? '';
        expect(label, `${locale} ${mode}`).not.toMatch(/[a-z]+_[a-z]+/);
        expect(label, `${locale} ${mode}`).toBe(serverModeLabel(locale, mode));
        labels.add(label);
      }
      // Each mode has its own label, and none is the unknown-mode fallback.
      expect(labels.size).toBe(modes.length);
      expect(labels.has(serverModeLabel(locale, 'future_mode'))).toBe(false);
    }
  });

  it('falls back to a generic localized label for a mode this bundle does not know', () => {
    expect(serverModeLabel('en', 'future_mode')).toBe('Server');
    expect(serverModeLabel('ko', 'future_mode')).toBe('서버');
    expect(serverModeLabel('en', 'toString')).toBe('Server');
  });

  it('prefers the live instance and the newest sequence', () => {
    const state = snapshot();
    const read = (next: WebUiSnapshot): (string | undefined)[] => ['instance', 'sequence'].map((id) => value('en', next, id));
    expect(read({ ...state, serverInstanceId: 'srv_live', lastSequence: 9, catalogSequence: 3 })).toEqual(['srv_live', '9']);
    expect(read({ ...state, serverInstanceId: null, lastSequence: null, catalogSequence: 3 })).toEqual(['srv_20260912_a', '3']);
    const fences = { ...state.resourceFences, operationsSnapshot: 5 };
    expect(read({ ...state, lastSequence: null, catalogSequence: null, resourceFences: fences })[1]).toBe('5');
  });

  it('prints unknown for absent values in the active locale', () => {
    const state = { ...snapshot(), serverInstanceId: null, lastSequence: null, catalogSequence: null };
    const bootstrap = state.bootstrap;
    if (bootstrap === null) throw new Error('Missing bootstrap fixture');
    const blank = { ...state, bootstrap: { ...bootstrap, server: { ...bootstrap.server, server_instance_id: '' } } };
    for (const id of ['instance', 'sequence']) { expect(value('en', blank, id)).toBe('unknown'); expect(value('ko', blank, id)).toBe('알 수 없음'); }
  });
});

describe('paletteModelMatches', () => {
  const catalog = [
    entry('mdl_qwen_unloaded', 'Qwen3-8B-4bit', 'unloaded'),
    entry('mdl_llama', 'Llama-3.1-8B', 'unloaded'),
    entry('mdl_qwen_ready', 'qwen3-0.6b-4bit', 'ready'),
    entry('mdl_qwen_loading', 'Qwen2.5-7B', 'loading'),
  ];

  it('matches display name and id substrings case-insensitively, loaded first', () => {
    expect(paletteModelMatches(catalog, 'QWEN').map((item) => item.identity.id)).toEqual(['mdl_qwen_ready', 'mdl_qwen_loading', 'mdl_qwen_unloaded']);
    expect(paletteModelMatches(catalog, '  mdl_LLAMA ').map((item) => item.identity.id)).toEqual(['mdl_llama']);
    expect(paletteModelMatches(catalog, '8b').map((item) => item.identity.id)).toEqual(['mdl_llama', 'mdl_qwen_unloaded']);
  });

  it('returns nothing for an empty query or no match', () => {
    expect(paletteModelMatches(catalog, '')).toEqual([]);
    expect(paletteModelMatches(catalog, '   ')).toEqual([]);
    expect(paletteModelMatches(catalog, 'mistral')).toEqual([]);
  });

  it('caps the hits at twenty by default and at an explicit limit', () => {
    const many = Array.from({ length: 30 }, (_, index) => entry(`mdl_${String(index).padStart(2, '0')}`, `model-${String(index).padStart(2, '0')}`, index === 29 ? 'ready' : 'unloaded'));
    const hits = paletteModelMatches(many, 'model');
    expect(hits).toHaveLength(PALETTE_MODEL_LIMIT);
    expect(PALETTE_MODEL_LIMIT).toBe(20);
    expect(hits[0].identity.id).toBe('mdl_29');
    expect(paletteModelMatches(many, 'model', 3)).toHaveLength(3);
  });
});

// The status bar's data, derived from the snapshot Activity reads (#3520).
describe('status bar data', () => {
  type Sample = WebUiSnapshot['runtimeHistory'][number];
  const measured = (value: number | null, unit: string, reason: string | null = null): MeasuredValue => ({ value, unit, scope: 'model', measured_at: value === null ? null : '2026-11-29T00:00:00Z', reason });
  const sample = (receivedAt: number, counters: Record<string, number | null>, slots: Partial<RuntimeSnapshot['slots']> = {}, reason: string | null = null): Sample => ({
    receivedAt,
    runtime: {
      schema_version: 'webui.ui-api.v1', server_instance_id: 'srv', model_id: 'mdl_ready', revision: 1, snapshot_sequence: receivedAt,
      measurements: Object.fromEntries(Object.entries(counters).map(([name, value]) => [name, measured(value, 'tokens', value === null ? reason : null)])),
      settings: {} as RuntimeSnapshot['settings'],
      slots: { available: true, reason: null, measured_at: null, configured_parallelism: 1, effective_parallelism: 1, request_context_tokens: null, shared_pool_context_tokens: null, items: [], ...slots },
    },
  });
  const observed = (history: Sample[], state: ModelLifecycleState = 'ready'): WebUiSnapshot => ({
    ...snapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'streaming', catalogSequence: 1,
    catalog: [entry('mdl_ready', 'alpha', state)], selectedModelId: 'mdl_ready',
    runtimes: new Map(history.slice(-1).map((latest) => [latest.runtime.model_id, latest.runtime])), runtimeHistory: history,
  });

  it('derives tokens per second from the growth of the decode counters between two samples', () => {
    const history = [
      sample(1, { decode_tokens_total: 100, decode_time_us_total: 4_000_000 }),
      sample(2, { decode_tokens_total: 100, decode_time_us_total: 4_000_000 }),
      sample(3, { decode_tokens_total: 180, decode_time_us_total: 6_000_000 }),
      sample(4, { decode_tokens_total: 180, decode_time_us_total: 6_000_000 }),
    ];
    // 80 tokens in 2 s, the most recent interval that decoded anything; never the lifetime average (30/s).
    expect(currentTokensPerSecond(history)).toBe(40);
    expect(currentTokensPerSecond(history.slice(0, 2))).toBeNull();
    expect(currentTokensPerSecond([])).toBeNull();
  });

  it('counts a counter the server had not published yet as zero, and falls back to the route counters of a single-stream provider', () => {
    expect(currentTokensPerSecond([sample(1, { decode_tokens_total: null, decode_time_us_total: null }), sample(2, { decode_tokens_total: 50, decode_time_us_total: 1_000_000 })])).toBe(50);
    expect(currentTokensPerSecond([
      sample(1, { decode_tokens_total: null, decode_time_us_total: null, completion_tokens_total: 10, generation_time_ms_total: 1_000 }),
      sample(2, { decode_tokens_total: null, decode_time_us_total: null, completion_tokens_total: 40, generation_time_ms_total: 2_500 }),
    ])).toBe(20);
  });

  it('skips an interval in which the counters fell or no time passed, and never divides by zero', () => {
    // The counters are loaded-provider lifetime totals: a model reloaded on the same server instance starts them again from zero.
    const reloaded = [
      sample(1, { decode_tokens_total: 100, decode_time_us_total: 2_000_000 }),
      sample(2, { decode_tokens_total: 160, decode_time_us_total: 3_000_000 }),
      sample(3, { decode_tokens_total: 20, decode_time_us_total: 500_000 }),
    ];
    // The fall from 160 to 20 is no interval at all; the latest one that grew is still 60 tokens in 1 s.
    expect(currentTokensPerSecond(reloaded)).toBe(60);
    // Tokens with no decode time, or no new tokens with more time, are no rate.
    expect(currentTokensPerSecond([sample(1, { decode_tokens_total: 10, decode_time_us_total: 1_000 }), sample(2, { decode_tokens_total: 40, decode_time_us_total: 1_000 })])).toBeNull();
    expect(currentTokensPerSecond([sample(1, { decode_tokens_total: 10, decode_time_us_total: 1_000 }), sample(2, { decode_tokens_total: 10, decode_time_us_total: 9_000 })])).toBeNull();
    expect(currentTokensPerSecond([sample(1, { decode_tokens_total: 0, decode_time_us_total: 0 }), sample(2, { decode_tokens_total: 0, decode_time_us_total: 0 })])).toBeNull();
    // Every result is finite and positive.
    for (const history of [reloaded, reloaded.slice(1), reloaded.slice(0, 2)]) {
      const rate = currentTokensPerSecond(history);
      if (rate !== null) expect(Number.isFinite(rate) && rate > 0).toBe(true);
    }
  });

  it('reads the samples of the current server instance only: a restart clears the history the rate is taken from', () => {
    const before = sample(1, { decode_tokens_total: 5_000, decode_time_us_total: 50_000_000 });
    const after = { ...sample(2, { decode_tokens_total: 30, decode_time_us_total: 1_000_000 }), runtime: { ...sample(2, { decode_tokens_total: 30, decode_time_us_total: 1_000_000 }).runtime, server_instance_id: 'srv-restarted' } };
    const history = appendRuntimeHistory(appendRuntimeHistory([], before.runtime, 10_000), after.runtime, 14_000);
    expect(history.map((entry) => entry.runtime.server_instance_id)).toEqual(['srv-restarted']);
    // One sample of the new instance brackets nothing yet.
    expect(currentTokensPerSecond(history)).toBeNull();
  });

  it('is hidden until an authenticated session knows a running model, and observes one without selecting it', () => {
    expect(shellThroughput('en', initialSnapshot())).toEqual({ state: 'hidden' });
    expect(shellThroughput('en', observed([], 'unloaded'))).toEqual({ state: 'hidden' });
    // A fresh session selects nothing: the bar reads the running model the provider observes on its own.
    const history = [sample(1, { decode_tokens_total: 0, decode_time_us_total: 0 }), sample(2, { decode_tokens_total: 80, decode_time_us_total: 2_000_000 })];
    const unselected = { ...observed(history), selectedModelId: null };
    expect(observedModelId(unselected)).toBe('mdl_ready');
    expect(shellThroughput('en', unselected)).toEqual({ state: 'live', label: 'Tokens per second', text: '40 tokens/s', busy: false });
    expect(unselected.selectedModelId).toBeNull();
    // Before the first sample of that model the rate is pending, not "nothing selected".
    expect(shellThroughput('en', { ...unselected, runtimes: new Map(), runtimeHistory: [] })).toEqual({ state: 'pending', label: 'Tokens per second', text: t('en', 'status.throughput.pending') });
    // A selection the server does not run is never overridden: the bar says so.
    const stopped = { ...unselected, catalog: [...unselected.catalog, entry('mdl_stopped', 'beta', 'unloaded')], selectedModelId: 'mdl_stopped' };
    expect(shellThroughput('en', stopped)).toEqual({ state: 'unavailable', text: t('en', 'status.throughput.unavailable'), reason: t('en', 'status.throughput.unobserved') });
  });

  it('observes the selection first, otherwise the first running model in status-bar order, and nothing when none runs', () => {
    const base = { ...observed([]), selectedModelId: null };
    const catalog = [entry('mdl_b', 'bravo', 'ready'), entry('mdl_l', 'aaa', 'loading'), entry('mdl_a', 'alpha', 'ready'), entry('mdl_u', 'aardvark', 'unloaded')];
    expect(observedModelId({ ...base, catalog })).toBe('mdl_a');
    expect(observedModelId({ ...base, catalog: [entry('mdl_l', 'aaa', 'loading'), entry('mdl_u', 'aardvark', 'unloaded')] })).toBe('mdl_l');
    expect(observedModelId({ ...base, catalog: [entry('mdl_u', 'aardvark', 'unloaded')] })).toBeNull();
    expect(observedModelId({ ...base, catalog, selectedModelId: 'mdl_u' })).toBe('mdl_u');
  });

  it('keeps the history when the automatic model is selected, and drops it when the observed model changes', () => {
    const history = [sample(1, { decode_tokens_total: 0, decode_time_us_total: 0 }), sample(2, { decode_tokens_total: 80, decode_time_us_total: 2_000_000 })];
    const unselected = { ...observed(history), selectedModelId: null };
    const chosen = reduceWebUiSnapshot(unselected, { type: 'select-model', modelId: 'mdl_ready' });
    expect(chosen.runtimeHistory).toBe(unselected.runtimeHistory);
    expect(shellThroughput('en', chosen)).toMatchObject({ state: 'live', text: '40 tokens/s' });
    const other = reduceWebUiSnapshot({ ...chosen, catalog: [...chosen.catalog, entry('mdl_other', 'zulu', 'ready')] }, { type: 'select-model', modelId: 'mdl_other' });
    expect(other.runtimeHistory).toEqual([]);
    // A sample of a model observed earlier is never read as the current model's.
    expect(runtimeObservation({ ...other, runtimeHistory: history }).history).toEqual([]);
  });

  it('says why when the server runs without the metrics or the slots endpoint, in the same words Activity uses', () => {
    const metricsOff = observed([sample(1, { decode_tokens_total: null, decode_time_us_total: null }, {}, 'metrics disabled; restart with --metrics')]);
    expect(shellThroughput('en', metricsOff)).toEqual({ state: 'unavailable', text: t('en', 'status.throughput.unavailable'), reason: t('en', 'activity.reason.metrics_disabled') });
    const bothOff = observed([sample(1, { decode_tokens_total: null }, { available: false, reason: 'slots disabled; restart with --slots' }, 'metrics disabled; restart with --metrics')]);
    expect(shellThroughput('ko', bothOff)).toMatchObject({ state: 'unavailable', reason: `${t('ko', 'activity.reason.metrics_disabled')} ${t('ko', 'activity.slots_reason.disabled')}` });
    // The wording must still be the server's: the mapping is by exact string.
    const source = readFileSync(join(import.meta.dirname, '../../src/server/webui/runtime.rs'), 'utf8');
    for (const reason of ['metrics disabled; restart with --metrics', 'slots disabled; restart with --slots']) expect(source).toContain(`"${reason}"`);
    for (const counter of ['decode_tokens_total', 'decode_time_us_total', 'completion_tokens_total', 'generation_time_ms_total']) expect(source).toContain(`"${counter}"`);
  });

  it('is pending before a completed request is bracketed, then live, and busy while a slot is decoding', () => {
    expect(shellThroughput('en', observed([sample(1, { decode_tokens_total: null, decode_time_us_total: null })]))).toEqual({ state: 'pending', label: 'Tokens per second', text: t('en', 'status.throughput.pending') });
    const decoding = { id: 0, processing: true } as RuntimeSnapshot['slots']['items'][number];
    const history = [sample(1, { decode_tokens_total: 0, decode_time_us_total: 0 }), sample(2, { decode_tokens_total: 79, decode_time_us_total: 2_000_000 }, { items: [decoding] })];
    expect(shellThroughput('en', observed(history))).toEqual({ state: 'live', label: 'Tokens per second', text: '39.5 tokens/s', busy: true });
  });

  it('gives every reachability other than live a recovery action that matches it', () => {
    const recover = { retry: vi.fn(), signIn: vi.fn(), reload: vi.fn() };
    const at = (connection: WebUiSnapshot['connection']): ReturnType<typeof shellReachability> => shellReachability('en', { ...observed([]), connection }, recover);
    expect(shellReachability('en', initialSnapshot(), recover)).toMatchObject({ kind: 'signed-out', text: 'No session key', recovery: { label: 'Enter key' } });
    expect(at('streaming')).toMatchObject({ kind: 'live', text: 'Server reachable' });
    expect(at('streaming').recovery).toBeUndefined();
    // A session that answers before its catalog has arrived is still being reached, and keeps Retry.
    expect(shellReachability('en', { ...observed([]), connection: 'ready', catalogSequence: null }, recover)).toMatchObject({ kind: 'connecting', text: 'Reaching server', recovery: { label: 'Retry' } });
    for (const phase of ['bootstrapping', 'offline', 'stale', 'error'] as const) {
      const reachability = at(phase);
      expect(reachability.recovery?.label, phase).toBe('Retry');
      reachability.recovery?.onRecover();
    }
    expect(recover.retry).toHaveBeenCalledTimes(4);
    at('unauthorized').recovery?.onRecover();
    expect(recover.signIn).toHaveBeenCalledOnce();
    expect(at('schema-mismatch').recovery?.label).toBe('Reload');
    at('schema-mismatch').recovery?.onRecover();
    expect(recover.reload).toHaveBeenCalledOnce();
    // No recovery label may read as the login form's Connect button, which the router harness finds by /Connect|연결/.
    for (const locale of ['en', 'ko'] as const) for (const key of ['common.retry', 'common.enter_key', 'common.reload', 'status.models.open'] as const) expect(t(locale, key)).not.toMatch(/Connect|연결/i);
  });
});
