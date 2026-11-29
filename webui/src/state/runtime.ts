// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The one runtime data source the status bar and Activity both read. The synchronizer polls the
// runtime of exactly one model per tick, the observed model, and the reducer records its samples;
// this module says which model that is and derives what both surfaces show from those samples, so
// the bar and the screen can never disagree and nothing starts a second polling loop.
import type { CatalogEntry, ModelId, ModelLifecycleState, RuntimeSnapshot, WebUiSnapshot } from '../api/types';

// Lifecycle states that hold a worker, and so memory, on the server. `failed` and
// `unloaded` never count as loaded.
const LOADED_STATES: ReadonlySet<ModelLifecycleState> = new Set<ModelLifecycleState>(['ready', 'loading', 'draining', 'unloading']);

export function isLoadedState(state: ModelLifecycleState): boolean {
  return LOADED_STATES.has(state);
}

/** Ready before the other loaded states, then loaded before the rest, then by display name and id. */
export function compareByLoadedThenName(left: CatalogEntry, right: CatalogEntry): number {
  const rank = (entry: CatalogEntry): number => (entry.lifecycle.state === 'ready' ? 0 : isLoadedState(entry.lifecycle.state) ? 1 : 2);
  return rank(left) - rank(right)
    || left.identity.display_name.localeCompare(right.identity.display_name)
    || left.identity.id.localeCompare(right.identity.id);
}

/**
 * The model whose runtime the provider observes: the browser's selection when there is one,
 * otherwise the first running model in status-bar order (the first `ready` one by name, then any
 * other loaded one). Observing never selects: the selection stays null, so Chat and Settings are
 * unaffected, and Activity offers the automatic choice as its picker's empty option. Null when
 * nothing is selected and nothing runs.
 */
export function observedModelId(snapshot: Pick<WebUiSnapshot, 'selectedModelId' | 'catalog'>): ModelId | null {
  if (snapshot.selectedModelId !== null) return snapshot.selectedModelId;
  let best: CatalogEntry | null = null;
  for (const entry of snapshot.catalog) if (isLoadedState(entry.lifecycle.state) && (best === null || compareByLoadedThenName(entry, best) < 0)) best = entry;
  return best?.identity.id ?? null;
}

type RuntimeSample = WebUiSnapshot['runtimeHistory'][number];
const counter = (sample: RuntimeSample, name: string): number | null => {
  const value = sample.runtime.measurements[name]?.value;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
};

/**
 * Tokens per second over the most recent interval in which the observed model finished
 * decoding: the growth of the server's cumulative decode counters between two runtime samples
 * (decode-only time first, then the route-reported generation time a single-stream provider
 * publishes). The server reports no instantaneous rate, and a lifetime average is not "current",
 * so this is null until two samples bracket a completed request. A counter the server has not
 * published yet counts as zero against the first sample that carries it.
 */
export function currentTokensPerSecond(history: WebUiSnapshot['runtimeHistory']): number | null {
  for (const [tokens, time, unitsPerSecond] of [['decode_tokens_total', 'decode_time_us_total', 1_000_000], ['completion_tokens_total', 'generation_time_ms_total', 1_000]] as const) {
    for (let index = history.length - 1; index > 0; index -= 1) {
      const after = [counter(history[index], tokens), counter(history[index], time)];
      if (after[0] === null || after[1] === null) continue;
      const decoded = after[0] - (counter(history[index - 1], tokens) ?? 0);
      const elapsed = after[1] - (counter(history[index - 1], time) ?? 0);
      if (decoded > 0 && elapsed > 0) return decoded / (elapsed / unitsPerSecond);
    }
  }
  return null;
}

// The server's own words for an endpoint that is switched off (src/server/webui/runtime.rs);
// features/activity/reasons.test.ts fails if that wording drifts.
export const METRICS_DISABLED = 'metrics disabled; restart with --metrics';
export const SLOTS_DISABLED = 'slots disabled; restart with --slots';

/** Why a rate cannot exist for the observed model, as keys the caller localizes. */
export type RateBlocker = 'metrics-disabled' | 'slots-disabled';

/** What the status bar and Activity read about the observed model, from one set of samples. */
export interface RuntimeObservation {
  /** The observed model, or null when nothing is selected and nothing runs. */
  readonly modelId: ModelId | null;
  /** True when the browser chose the model; false when it is the automatic choice. */
  readonly selected: boolean;
  /** Whether the observed model holds a worker on the server right now. */
  readonly running: boolean;
  /** The latest runtime of the observed model, or undefined before its first sample. */
  readonly runtime: RuntimeSnapshot | undefined;
  /** The observed model's samples only, oldest first; a sample of a model observed before is never mixed in. */
  readonly history: WebUiSnapshot['runtimeHistory'];
  /** `currentTokensPerSecond` over `history`. */
  readonly tokensPerSecond: number | null;
  /** A slot of the observed model is decoding in the latest sample. */
  readonly busy: boolean;
  /** Endpoints that are off, so no rate can be measured; empty when nothing blocks it. */
  readonly blockers: ReadonlyArray<RateBlocker>;
}

const observations = new WeakMap<WebUiSnapshot, RuntimeObservation>();

/** The observation of `snapshot`, computed once per snapshot however many surfaces read it. */
export function runtimeObservation(snapshot: WebUiSnapshot): RuntimeObservation {
  const known = observations.get(snapshot);
  if (known !== undefined) return known;
  const modelId = observedModelId(snapshot);
  const entry = modelId === null ? undefined : snapshot.catalog.find((item) => item.identity.id === modelId);
  const runtime = modelId === null ? undefined : snapshot.runtimes.get(modelId);
  const history = modelId === null ? [] : snapshot.runtimeHistory.every((sample) => sample.runtime.model_id === modelId) ? snapshot.runtimeHistory : snapshot.runtimeHistory.filter((sample) => sample.runtime.model_id === modelId);
  const blockers: RateBlocker[] = [];
  if (runtime !== undefined && Object.values(runtime.measurements).some((metric) => metric.reason === METRICS_DISABLED)) blockers.push('metrics-disabled');
  if (runtime !== undefined && !runtime.slots.available && runtime.slots.reason === SLOTS_DISABLED) blockers.push('slots-disabled');
  const observation: RuntimeObservation = {
    modelId,
    selected: modelId !== null && snapshot.selectedModelId === modelId,
    running: entry !== undefined && isLoadedState(entry.lifecycle.state),
    runtime,
    history,
    tokensPerSecond: currentTokensPerSecond(history),
    busy: runtime?.slots.items.some((slot) => slot.processing) ?? false,
    blockers,
  };
  observations.set(snapshot, observation);
  return observation;
}
