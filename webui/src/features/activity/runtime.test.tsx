import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { initialSnapshot } from '../../state/reducer';
import type { CatalogEntry, MeasuredValue, RuntimeSnapshot, WebUiSnapshot } from '../../api/types';
import catalogFixture from '../../../../tests/fixtures/webui/examples/catalog.page.json';
import { shellThroughput } from '../../provider-surfaces';
import runtimeFixture from '../../../../tests/fixtures/webui/examples/runtime.snapshot.json';
import { validateRuntime } from '../../api/validation';
import { t } from '../../i18n/catalog';
import { ActivityPage, modelOptions } from './index';
import { RuntimeView } from './runtime';
import { visibleText } from '../../test-dom';
import type { RuntimeObservation } from '../../state/runtime';

let snapshot: WebUiSnapshot = initialSnapshot();
const actions = { refresh: vi.fn(async () => undefined), cancelOperation: vi.fn(async () => undefined), selectModel: vi.fn() };
vi.mock('../../state', () => ({ useWebUi: () => snapshot, useWebUiActions: () => actions }));
let cleanup = (): void => undefined;
beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); });
afterEach(() => { cleanup(); vi.clearAllMocks(); vi.unstubAllGlobals(); });
function mount(locale: 'en' | 'ko' = 'en'): HTMLDivElement {
  const element = document.createElement('div'); document.body.append(element);
  const root = createRoot(element);
  act(() => root.render(<ActivityPage locale={locale} />));
  cleanup = () => { act(() => root.unmount()); element.remove(); };
  return element;
}
// jsdom queues the native toggle event, so wait one task after activating a summary.
async function activate(target: Element | null | undefined): Promise<void> {
  await act(async () => { target?.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); await new Promise((resolve) => setTimeout(resolve, 0)); });
}
const at = '2026-09-15T00:00:00Z';
const measured = (value: number, unit: string): MeasuredValue => ({ value, unit, scope: 'model', measured_at: at, reason: 'Authoritative route completions' });
const missing = (unit: string, reason: string | null): MeasuredValue => ({ value: null, unit, scope: 'unknown', measured_at: null, reason });
function observe(measurements: Record<string, MeasuredValue>, extra: Partial<WebUiSnapshot> = {}): RuntimeSnapshot {
  const runtime = { ...validateRuntime(runtimeFixture), measurements };
  snapshot = { ...initialSnapshot(), connection: 'ready', selectedModelId: runtime.model_id, runtimes: new Map([[runtime.model_id, runtime]]), runtimeHistory: [{ receivedAt: Date.parse(at), runtime }], lastUpdatedAt: Date.parse(at), ...extra };
  return runtime;
}
// The four counter cards; the tokens-per-second card leads the row and is checked on its own.
const tiles = (element: Element): Element[] => [...element.querySelectorAll('[data-testid="runtime-summary"] .activity-metric:not(.activity-metric--rate)')];
/** A card's figure and unit, without the gap CSS draws between them. */
const figure = (card: Element | null): string => (card?.querySelector('.uic-stat-card__value-row')?.textContent ?? '').replace(/\s/g, '');
const observationOf = (runtime: RuntimeSnapshot, history: WebUiSnapshot['runtimeHistory'] = []): RuntimeObservation => ({ modelId: runtime.model_id, selected: true, running: true, runtime, history, tokensPerSecond: null, busy: false, blockers: [] });

describe('runtime summary tiles', () => {
  it.each(['en', 'ko'] as const)('always shows four %s tiles in order, keeping measured zero and unknown apart', (locale) => {
    observe({ active_requests: measured(0, 'requests'), completion_tokens_total: missing('tokens', 'metrics disabled; restart with --metrics'), queued_requests: missing('requests', 'a reason the page has never seen'), gpu_utilization: missing('percent', 'not measured by mlxcel') });
    const element = mount(locale);
    const [active, completed, tokens, queued] = tiles(element);
    expect(tiles(element).map((tile) => tile.querySelector('.uic-stat-card__label')?.textContent)).toEqual(['active_requests', 'completed_requests_total', 'completion_tokens_total', 'queued_requests'].map((name) => t(locale, `activity.metric.${name}` as 'activity.metric.active_requests')));
    expect(figure(active)).toBe(t(locale, 'activity.unit.requests', { value: '0' }).replace(/\s/g, ''));
    // Absent from the snapshot and null both read unknown, never 0.
    for (const tile of [completed, tokens, queued]) expect(tile.querySelector('.uic-stat-card__value')?.textContent).toBe(t(locale, 'format.unknown'));
    expect(tokens.textContent).toContain(t(locale, 'activity.reason.metrics_disabled'));
    expect(queued.textContent).toContain(t(locale, 'activity.reason.see_details'));
    expect(completed.textContent).toContain(t(locale, 'activity.reason.counter_unavailable'));
    expect(completed.textContent).not.toContain(t(locale, 'activity.reason.see_details'));
    // Raw server reasons stay out of the tiles.
    for (const raw of ['metrics disabled', 'a reason the page has never seen', 'Authoritative route completions']) expect(element.querySelector('[data-testid="runtime-summary"]')?.textContent).not.toContain(raw);
    expect(element.querySelector('[data-testid="runtime-summary"]')?.textContent).not.toContain('GPU');
  });
  it('reads a measurement without an observation time as such, not "Observed at" an unknown time', async () => {
    observe({ active_requests: { ...measured(2, 'requests'), measured_at: null } });
    const element = mount('en');
    await activate(element.querySelector('.activity-measurement-details > button'));
    const active = [...element.querySelectorAll('.activity-measurements li')][0];
    expect(active.textContent).toContain(t('en', 'activity.unknown_time'));
    expect(active.textContent).not.toContain(t('en', 'activity.observed_at', { time: '' }).trim());
  });
  it('draws the active-request sparkline as one path once two samples exist', () => {
    const runtime = observe({ active_requests: measured(1, 'requests') });
    let element = mount();
    expect(element.querySelector('.activity-sparkline')).toBeNull();
    cleanup();
    const samples = Array.from({ length: 150 }, (_, index) => ({ receivedAt: Date.parse(at) + index * 2000, runtime: index % 7 === 0 ? { ...runtime, measurements: { active_requests: missing('requests', 'counter unavailable') } } : runtime }));
    snapshot = { ...snapshot, runtimeHistory: samples, lastUpdatedAt: samples.at(-1)?.receivedAt ?? null };
    element = mount();
    const svg = element.querySelector('[data-testid="runtime-summary"] .activity-sparkline');
    expect(svg?.getAttribute('role')).toBe('img');
    expect(svg?.getAttribute('aria-label')).toBe(t('en', 'activity.chart.label'));
    // The samples and the base line they stand on.
    expect(svg?.children).toHaveLength(2);
    // One bar per non-null sample, from the base line up; gaps stay blank.
    const bars = [...(svg?.querySelector('path')?.getAttribute('d') ?? '').matchAll(/M[\d.]+ ([\d.]+)V([\d.]+)/g)];
    expect(bars).toHaveLength(samples.length - Math.ceil(150 / 7));
    for (const [, base, top] of bars) expect(Number(top)).toBeLessThan(Number(base));
    expect(svg?.querySelector('.activity-sparkline__base')).not.toBeNull();
    expect(svg?.querySelector('circle')).toBeNull();
  });
  it('keeps a trailing run of missing samples blank at the right edge of the sparkline', () => {
    const runtime = observe({ active_requests: measured(1, 'requests') });
    const unloaded = { ...runtime, measurements: { active_requests: missing('requests', 'model provider is not loaded; no live counters are available') } };
    // The last 60 s of the 300 s window have no measurement: that stretch must stay blank, not slide the older ones right.
    const samples = Array.from({ length: 150 }, (_, index) => ({ receivedAt: Date.parse(at) + index * 2000, runtime: index >= 120 ? unloaded : runtime }));
    snapshot = { ...snapshot, runtimeHistory: samples, lastUpdatedAt: samples.at(-1)?.receivedAt ?? null };
    const svg = mount().querySelector('[data-testid="runtime-summary"] .activity-sparkline');
    const width = Number(svg?.getAttribute('viewBox')?.split(' ')[2]);
    const xs = [...(svg?.querySelector('path')?.getAttribute('d') ?? '').matchAll(/M([\d.]+) ([\d.]+)V/g)].map((match) => Number(match[1]));
    expect(xs).toHaveLength(120);
    const lastX = xs.at(-1) ?? width;
    expect(lastX).toBeLessThan(width * 0.85);
  });
  it('shows five decorative loading cards under one localized status until the first sample', () => {
    const runtime = validateRuntime(runtimeFixture);
    snapshot = { ...initialSnapshot(), connection: 'polling', selectedModelId: runtime.model_id };
    const element = mount('ko');
    expect(tiles(element)).toHaveLength(4);
    expect(element.querySelectorAll('[data-testid="runtime-summary"] .activity-metric--rate')).toHaveLength(1);
    const statuses = [...element.querySelectorAll('.activity-runtime [role="status"]')];
    expect(statuses.map((status) => status.textContent)).toEqual([t('ko', 'activity.waiting')]);
    expect(element.querySelector('[aria-label="Loading"]')).toBeNull();
    const shapes = [...element.querySelectorAll('[data-testid="runtime-summary"] .astryx-skeleton')];
    expect(shapes.length).toBeGreaterThanOrEqual(5);
    for (const shape of shapes) expect(shape.getAttribute('aria-hidden')).toBe('true');
    expect(element.textContent).not.toContain('N/A');
  });
  it('waits for a sample instead of showing a re-selected model\'s old tiles under the stale banner', () => {
    // select-model clears the history but keeps the model's last runtime in the shared map.
    const runtime = validateRuntime(runtimeFixture);
    const element = document.createElement('div'); document.body.append(element);
    const root = createRoot(element);
    act(() => root.render(<RuntimeView observation={observationOf(runtime)} points={[]} historyEnd={null} locale="en" stale={false} runtimeStale />));
    cleanup = () => { act(() => root.unmount()); element.remove(); };
    expect([...element.querySelectorAll('.activity-runtime [role="status"]')].map((status) => status.textContent)).toEqual([t('en', 'activity.waiting')]);
    expect(element.textContent).not.toContain(t('en', 'activity.stale'));
    expect(element.textContent).not.toContain(t('en', 'activity.runtime_stale'));
    expect(element.querySelector('.uic-stat-card__value')?.textContent ?? '').toBe('');
    // The first sample brings the tiles.
    act(() => root.render(<RuntimeView observation={observationOf(runtime, [{ receivedAt: 1, runtime }])} points={[]} historyEnd={1} locale="en" stale={false} runtimeStale={false} />));
    expect(element.querySelector('.activity-runtime [role="status"]')).toBeNull();
    expect(tiles(element)).toHaveLength(4);
    expect(element.querySelector('[data-testid="runtime-summary"]')?.getAttribute('aria-busy')).toBeNull();
  });
  it('keeps a localized empty state without a sample while observations are stale', () => {
    const runtime = validateRuntime(runtimeFixture);
    snapshot = { ...initialSnapshot(), connection: 'offline', selectedModelId: runtime.model_id };
    const element = mount();
    expect(tiles(element)).toHaveLength(0);
    expect(element.textContent).toContain(t('en', 'activity.unavailable'));
    expect(element.textContent).not.toContain('N/A');
  });
});

describe('an endpoint that is off', () => {
  it.each(['en', 'ko'] as const)('replaces the five cards and the slot table with one %s notice', (locale) => {
    const reason = 'metrics disabled; restart with --metrics';
    const runtime = observe(Object.fromEntries(['active_requests', 'completed_requests_total', 'completion_tokens_total', 'queued_requests'].map((name) => [name, missing('requests', reason)])));
    const off = { ...runtime, slots: { ...runtime.slots, available: false, reason: 'slots disabled; restart with --slots', items: [] } };
    snapshot = { ...snapshot, runtimes: new Map([[off.model_id, off]]), runtimeHistory: [{ receivedAt: Date.parse(at), runtime: off }] };
    const element = mount(locale);
    expect(element.querySelector('[data-testid="runtime-summary"]')).toBeNull();
    expect(element.querySelector('.activity-slots')).toBeNull();
    const notice = element.querySelector('[data-testid="activity-blocked"]')?.textContent ?? '';
    for (const key of ['activity.reason.metrics_disabled', 'activity.slots_reason.disabled'] as const) {
      expect(notice).toContain(t(locale, key));
      expect(element.textContent?.split(t(locale, key))).toHaveLength(2);
    }
  });
  it('still says why there are no slots when the notice names something else', () => {
    const runtime = observe(Object.fromEntries(['active_requests', 'completed_requests_total', 'completion_tokens_total', 'queued_requests'].map((name) => [name, missing('requests', 'metrics disabled; restart with --metrics')])));
    const broken = { ...runtime, slots: { ...runtime.slots, available: false, reason: 'slot registry is unavailable', items: [] } };
    snapshot = { ...snapshot, runtimes: new Map([[broken.model_id, broken]]), runtimeHistory: [{ receivedAt: Date.parse(at), runtime: broken }] };
    const element = mount('en');
    expect(element.querySelector('[data-testid="activity-blocked"]')?.textContent).toBe(t('en', 'activity.reason.metrics_disabled'));
    expect(element.querySelector('.activity-slots')?.textContent).toContain(t('en', 'activity.slots_reason.registry'));
  });
});

describe('tokens per second, shared with the status bar', () => {
  const entry = (state: 'ready' | 'unloaded') => ({ ...catalogFixture.items[0], identity: { ...catalogFixture.items[0].identity, id: validateRuntime(runtimeFixture).model_id, display_name: 'Observed Model' }, lifecycle: { ...catalogFixture.items[0].lifecycle, state } }) as CatalogEntry;
  const sample = (receivedAt: number, tokens: number, us: number, processing = false): WebUiSnapshot['runtimeHistory'][number] => {
    const runtime = validateRuntime(runtimeFixture);
    return { receivedAt, runtime: { ...runtime, measurements: { ...runtime.measurements, decode_tokens_total: measured(tokens, 'tokens'), decode_time_us_total: measured(us, 'us') }, slots: { ...runtime.slots, available: true, reason: null, items: [{ id: 0, processing, prompt_tokens: null, cached_prompt_tokens: null, decoded_tokens: null }] } } };
  };
  function live(selected: boolean, history: WebUiSnapshot['runtimeHistory']): WebUiSnapshot {
    const runtime = history.at(-1)?.runtime ?? validateRuntime(runtimeFixture);
    return { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'ready', catalog: [entry('ready')], catalogSequence: 1, selectedModelId: selected ? runtime.model_id : null, runtimes: new Map([[runtime.model_id, runtime]]), runtimeHistory: history, lastUpdatedAt: history.at(-1)?.receivedAt ?? null };
  }
  it.each(['en', 'ko'] as const)('leads the row with the status bar\'s own %s figure, without a selection', (locale) => {
    snapshot = live(false, [sample(1, 100, 1_000_000), sample(2_001, 140, 2_000_000, true)]);
    const element = mount(locale);
    const rate = element.querySelector('[data-testid="activity-rate"]');
    const bar = shellThroughput(locale, snapshot);
    expect(bar.state).toBe('live');
    expect(figure(rate)).toBe(bar.state === 'live' ? bar.text.replace(/\s/g, '') : '');
    expect(rate?.getAttribute('aria-label')).toContain(bar.state === 'live' ? bar.text : '?');
    expect(rate?.textContent).toContain(t(locale, 'activity.rate_busy'));
    // The picker's empty option names the model observed automatically; the selection stays empty.
    expect(modelOptions(snapshot.catalog, locale, 'Observed Model')[0].label).toBe(t(locale, 'activity.auto', { name: 'Observed Model' }));
    expect(actions.selectModel).not.toHaveBeenCalled();
  });
  it('reads not yet measured before two samples bracket a completed request, as the status bar does', () => {
    snapshot = live(true, [sample(1, 100, 1_000_000)]);
    const rate = mount().querySelector('[data-testid="activity-rate"]');
    expect(rate?.querySelector('.uic-stat-card__value')?.textContent).toBe(t('en', 'format.not_measured'));
    expect(rate?.textContent).toContain(t('en', 'activity.rate_pending'));
    expect(shellThroughput('en', snapshot)).toMatchObject({ state: 'pending' });
  });
  it('says why when metrics are off, in the words the status bar uses', () => {
    const base = sample(1, 0, 0);
    const off = { ...base, runtime: { ...base.runtime, measurements: { ...base.runtime.measurements, decode_tokens_total: missing('tokens', 'metrics disabled; restart with --metrics') } } };
    snapshot = live(true, [off]);
    const element = mount();
    expect(element.querySelector('[data-testid="activity-rate"]')).toBeNull();
    expect(element.querySelector('[data-testid="activity-blocked"]')?.textContent).toContain(t('en', 'activity.reason.metrics_disabled'));
    // Said once on the page.
    expect(element.textContent?.split(t('en', 'activity.reason.metrics_disabled'))).toHaveLength(2);
    expect(shellThroughput('en', snapshot)).toMatchObject({ state: 'unavailable', reason: t('en', 'activity.reason.metrics_disabled') });
  });
  it('shows no rate when the status bar shows none, even with a measurable rate in the samples', () => {
    const page = (): { rate: Element | null; notice: string | null | undefined } => { const element = mount(); return { rate: element.querySelector('[data-testid="activity-rate"]'), notice: element.querySelector('[data-testid="activity-blocked"]')?.textContent }; };
    // Slots off, metrics on: the counters still bracket a request, but the bar reads unavailable.
    const slotsOff = [sample(1, 100, 1_000_000), sample(2_001, 140, 2_000_000)].map((item) => ({ ...item, runtime: { ...item.runtime, slots: { ...item.runtime.slots, available: false, reason: 'slots disabled; restart with --slots', items: [] } } }));
    snapshot = live(true, slotsOff);
    expect(shellThroughput('en', snapshot)).toMatchObject({ state: 'unavailable', reason: t('en', 'activity.slots_reason.disabled') });
    { const { rate, notice } = page(); expect(rate).toBeNull(); expect(notice).toContain(t('en', 'activity.slots_reason.disabled')); }
    // The selected model stopped after a rate was measured: its samples remain, the bar reads unavailable.
    snapshot = { ...live(true, [sample(1, 100, 1_000_000), sample(2_001, 140, 2_000_000)]), catalog: [entry('unloaded'), { ...entry('ready'), identity: { ...entry('ready').identity, id: 'mdl_running', display_name: 'Other Model' } }] };
    expect(shellThroughput('en', snapshot)).toMatchObject({ state: 'unavailable', reason: t('en', 'status.throughput.unobserved') });
    { const { rate, notice } = page(); expect(rate).toBeNull(); expect(notice).toContain(t('en', 'activity.reason.not_loaded')); }
  });
});

describe('All measurements and sources', () => {
  it.each(['en', 'ko'] as const)('puts the %s unavailable count in the summary and renders the list only while open', async (locale) => {
    observe({ active_requests: measured(0, 'requests'), gpu_utilization: missing('percent', 'not measured by mlxcel'), ttft: missing('ms', 'request-send to first output token timing is not available in runtime counters') });
    const element = mount(locale);
    const details = element.querySelector('.activity-measurement-details');
    const summary = details?.querySelector(':scope > button > span:not([aria-hidden])');
    const badge = summary?.querySelector('.ds-badge');
    expect(badge?.textContent).toBe(t(locale, 'activity.unavailable_badge', { count: '2' }));
    expect(summary?.textContent).toBe(`${t(locale, 'activity.metric_details')} ${t(locale, 'activity.unavailable_badge', { count: '2' })}`);
    expect(element.textContent).not.toContain('Unavailable measurements');
    // Closed: nothing but the trigger is built; the region it controls stays empty.
    const toggle = details?.querySelector(':scope > button');
    expect(toggle?.getAttribute('aria-expanded')).toBe('false');
    expect(details?.querySelector('.astryx-collapsible-content > div')?.childNodes).toHaveLength(0);
    await activate(badge);
    expect(toggle?.getAttribute('aria-expanded')).toBe('true');
    const text = details?.textContent ?? '';
    expect(text).toContain(t(locale, 'activity.memory'));
    expect(text).toContain(t(locale, 'activity.timing'));
    expect(text).toContain('not measured by mlxcel');
    expect(text).toContain('Authoritative route completions');
    expect(text).toContain(t(locale, 'activity.scope', { scope: t(locale, 'activity.scope.model') }));
    expect(text).toContain(t(locale, 'activity.scope', { scope: t(locale, 'activity.scope.unknown') }));
    expect(text).toContain(t(locale, 'activity.history.note'));
    expect(text).toContain(t(locale, 'activity.chart.point', { value: '0' }));
    expect(text).not.toContain('N/A');
  });
  it('omits the badge when every measurement has a value', () => {
    observe({ active_requests: measured(0, 'requests') });
    const element = mount();
    expect(element.querySelector('.activity-measurement-details .ds-badge')).toBeNull();
  });
  it('falls back to the unknown scope label for a scope the schema has not caught up to', async () => {
    // Schema validation keeps `scope` to the known union today; this simulates a future
    // server value that reaches the page before this build knows about it.
    const future = { ...measured(1, 'requests'), scope: 'gpu' } as unknown as MeasuredValue;
    observe({ active_requests: future });
    const element = mount();
    await activate(element.querySelector('.activity-measurement-details > button'));
    const text = element.querySelector('.activity-measurement-details')?.textContent ?? '';
    expect(text).toContain(t('en', 'activity.scope', { scope: t('en', 'activity.scope.unknown') }));
    expect(text).not.toContain('undefined');
  });
});

describe('slot table', () => {
  const slots = (overrides: Partial<RuntimeSnapshot['slots']>): void => {
    const runtime = observe({});
    const next = { ...runtime, slots: { ...runtime.slots, available: true, reason: null, measured_at: at, request_context_tokens: 40960, ...overrides } };
    snapshot = { ...snapshot, runtimes: new Map([[runtime.model_id, next]]) };
  };
  const cells = (element: Element): string[][] => [...element.querySelectorAll('[data-testid="activity-slot-table"] tbody tr')].map((row) => [...row.querySelectorAll('td')].map((cell) => visibleText(cell)));
  it('reads a processing slot without a count as unknown and an idle one as empty', () => {
    slots({ items: [{ id: 0, processing: true, prompt_tokens: 21, cached_prompt_tokens: 3, decoded_tokens: 5 }, { id: 1, processing: true, prompt_tokens: null, cached_prompt_tokens: null, decoded_tokens: null }, { id: 2, processing: false, prompt_tokens: null, cached_prompt_tokens: null, decoded_tokens: null }] });
    const element = mount();
    const unknown = t('en', 'format.unknown');
    expect(cells(element)).toEqual([
      ['0', 'Processing', '21 / 40,960 tokens', '5', '3'],
      ['1', 'Processing', unknown, unknown, unknown],
      ['2', 'Idle', '0 / 40,960 tokens', '', ''],
    ]);
    expect(element.querySelector('.activity-slot-meta')?.textContent).toBe(`${t('en', 'activity.parallel', { effective: unknown, configured: '4' })}${t('en', 'activity.context', { tokens: '40,960 tokens' })}${t('en', 'activity.pool', { tokens: unknown })}`);
    // Three slots do not overflow their box (jsdom lays nothing out): no region, no tab stop.
    const region = element.querySelector('.activity-slot-scroll');
    expect(region?.hasAttribute('role')).toBe(false);
    expect(region?.hasAttribute('tabindex')).toBe(false);
  });
  it('treats a zero request context the same as a missing one: unknown, no bar', () => {
    slots({ request_context_tokens: 0, items: [{ id: 0, processing: true, prompt_tokens: 12, cached_prompt_tokens: 1, decoded_tokens: 2 }, { id: 1, processing: false, prompt_tokens: null, cached_prompt_tokens: null, decoded_tokens: null }] });
    const element = mount();
    const noContext = t('en', 'activity.no_context');
    expect(cells(element)).toEqual([
      ['0', 'Processing', noContext, '2', '1'],
      ['1', 'Idle', noContext, '', ''],
    ]);
    expect(element.querySelector('[role="progressbar"]')).toBeNull();
  });
  it.each(['en', 'ko'] as const)('localizes the %s server slot reasons and keeps an unrecognized one behind a disclosure', async (locale) => {
    slots({ available: false, reason: 'slots disabled; restart with --slots', items: [] });
    let element = mount(locale);
    expect(element.textContent).toContain(t(locale, 'activity.slots_reason.disabled'));
    expect(element.querySelector('[data-testid="activity-slot-table"]')).toBeNull();
    if (locale === 'ko') expect(element.textContent).not.toContain('slots disabled');
    cleanup();
    slots({ available: false, reason: 'a brand new server reason', items: [] });
    element = mount(locale);
    expect(element.textContent).toContain(t(locale, 'activity.slots_reason.other'));
    const details = [...element.querySelectorAll('.ds-disclosure')].find((item) => item.querySelector(':scope > button')?.textContent === t(locale, 'activity.slots_reason.raw'));
    expect(details?.textContent).not.toContain('a brand new server reason');
    await activate(details?.querySelector(':scope > button'));
    expect(details?.textContent).toContain('a brand new server reason');
  });
  it('bounds the scroll region only past eight slots', () => {
    slots({ items: Array.from({ length: 9 }, (_, id) => ({ id, processing: false, prompt_tokens: null, cached_prompt_tokens: null, decoded_tokens: null })) });
    const element = mount();
    expect(element.querySelector('.activity-slot-scroll')?.hasAttribute('data-bounded')).toBe(true);
    cleanup();
    slots({ items: Array.from({ length: 8 }, (_, id) => ({ id, processing: false, prompt_tokens: null, cached_prompt_tokens: null, decoded_tokens: null })) });
    expect(mount().querySelector('.activity-slot-scroll')?.hasAttribute('data-bounded')).toBe(false);
  });
});
