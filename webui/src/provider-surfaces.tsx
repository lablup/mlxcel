import React from 'react';
import { WebUiHttpError } from './api/client';
import type { CatalogEntry, ConnectionPhase, ModelId, ModelLifecycleState, ServerMode, WebUiSnapshot } from './api/types';
import { ValidationError } from './api/validation';
// The first bundle imports seam modules directly, not the primitives barrel (see primitives.tsx).
import { Button } from './design-system/common-adapters';
import { ErrorBanner } from './design-system/common-feedback';
import { PageHeader } from './design-system/common-layout';
import { LoginView, SchemaMismatchView } from './design-system/local-components';
import { formatTokensPerSecond } from './design-system/format';
import type { ShellReachability, ShellThroughput } from './design-system/status-bar';
import type { Locale, StringKey } from './i18n/catalog';
import { t, testId } from './i18n/catalog';

export type AuthFailure = 'wrong-key' | 'offline' | 'forbidden' | 'schema' | 'generic';

export function classifyAuthFailure(error: unknown): AuthFailure {
  if (error instanceof WebUiHttpError) {
    if (error.status === 401) return 'wrong-key';
    if (error.status === 403) return 'forbidden';
    return 'generic';
  }
  if (error instanceof ValidationError || (error instanceof Error && error.name === 'ValidationError')) return 'schema';
  if (error instanceof TypeError || (error instanceof Error && /fetch|network|offline|connection/i.test(error.message))) return 'offline';
  return 'generic';
}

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

/** The models the server holds right now (not the browser's selection), in toolbar order. */
export function loadedModels(snapshot: WebUiSnapshot): ReadonlyArray<CatalogEntry> {
  return snapshot.catalog.filter((entry) => isLoadedState(entry.lifecycle.state)).sort(compareByLoadedThenName);
}

/**
 * What opening a model from a toolbar chip or the palette selects: the model while it is still in
 * the catalog, otherwise nothing, so Models opens with no inspector. The caller dispatches only
 * when this differs from the current selection, because a selection change restarts observation
 * and clears the runtime history.
 */
export function modelSelectionFor(snapshot: WebUiSnapshot, id: ModelId): ModelId | null {
  return snapshot.catalog.some((entry) => entry.identity.id === id) ? id : null;
}

const SERVER_MODE_KEYS: Readonly<Record<ServerMode, StringKey>> = {
  model_free: 'connection.mode.model_free',
  single_model: 'connection.mode.single_model',
  router_pool: 'connection.mode.router_pool',
};

/** The localized name of the server's bootstrap mode; a mode this bundle does not know reads as a generic label, never the raw identifier. */
export function serverModeLabel(locale: Locale, mode: string): string {
  return t(locale, Object.hasOwn(SERVER_MODE_KEYS, mode) ? SERVER_MODE_KEYS[mode as ServerMode] : 'connection.mode.unknown');
}

// The server's own words for an endpoint that is switched off (src/server/webui/runtime.rs);
// features/activity/reasons.test.ts fails if that wording drifts.
const METRICS_DISABLED = 'metrics disabled; restart with --metrics';
const SLOTS_DISABLED = 'slots disabled; restart with --slots';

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

/**
 * The status bar's tokens-per-second item, from the runtime samples of the selected model: the
 * one model the provider observes, and the same samples Activity reads. Nothing here selects a
 * model or starts a request: a selection change restarts observation and clears the history.
 */
export function shellThroughput(locale: Locale, snapshot: WebUiSnapshot): ShellThroughput {
  if (snapshot.auth.status !== 'authenticated' || snapshot.catalogSequence === null) return { state: 'hidden' };
  const running = snapshot.catalog.filter((entry) => isLoadedState(entry.lifecycle.state));
  if (running.length === 0) return { state: 'hidden' };
  const label = t(locale, 'status.throughput.label');
  const runtime = snapshot.selectedModelId !== null && running.some((entry) => entry.identity.id === snapshot.selectedModelId) ? snapshot.runtimes.get(snapshot.selectedModelId) : undefined;
  if (runtime === undefined) return { state: 'unavailable', label, reason: t(locale, 'status.throughput.unobserved') };
  const reasons = [
    Object.values(runtime.measurements).some((metric) => metric.reason === METRICS_DISABLED) ? t(locale, 'activity.reason.metrics_disabled') : null,
    !runtime.slots.available && runtime.slots.reason === SLOTS_DISABLED ? t(locale, 'activity.slots_reason.disabled') : null,
  ].filter((reason): reason is string => reason !== null);
  if (reasons.length > 0) return { state: 'unavailable', label, reason: reasons.join(' ') };
  const rate = currentTokensPerSecond(snapshot.runtimeHistory);
  if (rate === null) return { state: 'pending', label, text: t(locale, 'status.throughput.pending') };
  return { state: 'live', label, text: formatTokensPerSecond(rate, locale), busy: runtime.slots.items.some((slot) => slot.processing) };
}

const REACHABILITY: Readonly<Record<ConnectionPhase, ShellReachability['kind']>> = {
  idle: 'connecting',
  bootstrapping: 'connecting',
  ready: 'live',
  streaming: 'live',
  polling: 'live',
  offline: 'offline',
  stale: 'stale',
  unauthorized: 'unauthorized',
  forbidden: 'unauthorized',
  'schema-mismatch': 'error',
  error: 'error',
};
const REACHABILITY_KEYS: Readonly<Record<ShellReachability['kind'], StringKey>> = {
  live: 'status.reachability.live',
  connecting: 'status.reachability.connecting',
  'signed-out': 'status.reachability.signed_out',
  offline: 'status.reachability.offline',
  stale: 'status.reachability.stale',
  unauthorized: 'status.reachability.unauthorized',
  error: 'status.reachability.error',
};

/**
 * The status bar's reachability item and its recovery action. Signed out, the shell has asked
 * the server nothing, so it says so and offers the session-key form; a server that stopped
 * answering offers Retry; a schema mismatch offers Reload.
 */
export function shellReachability(locale: Locale, snapshot: WebUiSnapshot, recover: { readonly retry: () => void; readonly signIn: () => void; readonly reload: () => void }): ShellReachability {
  const phase = snapshot.connection;
  // A session that answers but has not delivered its catalog yet is still being reached: the
  // bar says so and offers Retry, so no state of it is left without a recovery action.
  const reached = REACHABILITY[phase] === 'live' && snapshot.catalogSequence === null ? 'connecting' : REACHABILITY[phase];
  const kind = snapshot.auth.status === 'signed-out' ? 'signed-out' : reached;
  const base = { kind, phase, text: t(locale, REACHABILITY_KEYS[kind]), title: connectionFooterLabel(locale, snapshot) };
  if (kind === 'live') return base;
  if (kind === 'signed-out' || kind === 'unauthorized') return { ...base, recovery: { label: t(locale, 'common.enter_key'), onRecover: recover.signIn } };
  if (phase === 'schema-mismatch') return { ...base, recovery: { label: t(locale, 'common.reload'), onRecover: recover.reload } };
  return { ...base, recovery: { label: t(locale, 'common.retry'), onRecover: recover.retry } };
}

export function connectionFooterLabel(locale: Locale, snapshot: WebUiSnapshot): string {
  if (snapshot.bootstrap === null) return t(locale, 'connection.ready');
  return t(locale, 'connection.footer.connected', {
    mode: serverModeLabel(locale, snapshot.bootstrap.server.mode),
    version: snapshot.bootstrap.server.build.version,
    status: connectionPhaseLabel(locale, snapshot.connection),
  });
}

export interface ConnectionFooterDetails {
  readonly instance: string;
  readonly sequence: string;
}

/** Internal identifiers for the footer's details disclosure; null before bootstrap. */
export function connectionFooterDetails(locale: Locale, snapshot: WebUiSnapshot): ConnectionFooterDetails | null {
  if (snapshot.bootstrap === null) return null;
  const unknown = t(locale, 'format.unknown');
  const instance = snapshot.serverInstanceId ?? snapshot.bootstrap.server.server_instance_id;
  const sequence = snapshot.lastSequence ?? snapshot.catalogSequence ?? snapshot.resourceFences.operationsSnapshot;
  return { instance: instance || unknown, sequence: sequence === null ? unknown : String(sequence) };
}

export function connectionPhaseLabel(locale: Locale, phase: ConnectionPhase): string {
  const key: Record<ConnectionPhase, StringKey> = {
    idle: 'connection.status.idle',
    bootstrapping: 'connection.status.bootstrapping',
    ready: 'connection.status.ready',
    streaming: 'connection.status.streaming',
    polling: 'connection.status.polling',
    offline: 'connection.status.offline',
    stale: 'connection.status.stale',
    unauthorized: 'connection.status.unauthorized',
    forbidden: 'connection.status.forbidden',
    'schema-mismatch': 'connection.status.schema_mismatch',
    error: 'connection.status.error',
  };
  return t(locale, key[phase]);
}

export interface ProductConnectionSurfaceProps {
  readonly locale: Locale;
  readonly title: string;
  readonly titleTestId: string;
  readonly snapshot: WebUiSnapshot;
  readonly authFailure: AuthFailure | null;
  readonly onLogin: (token: string) => void;
  readonly onLogout: () => void;
  readonly onRetry: () => void;
  readonly onRecoverSchema: () => void;
}

export function ProductConnectionSurface(props: ProductConnectionSurfaceProps): React.JSX.Element {
  if (props.snapshot.auth.status !== 'authenticated') {
    return <SignedOutSurface {...props} />;
  }
  if (props.snapshot.connection === 'schema-mismatch') {
    return <SchemaSurface {...props} />;
  }
  return <AuthenticatedSurface {...props} />;
}

function SignedOutSurface(props: ProductConnectionSurfaceProps): React.JSX.Element {
  if (props.authFailure === 'schema') return <SchemaSurface {...props} />;
  return (
    <div className="screen-stack">
      <PageHeader className="connection-prompt" title={props.title} titleTestId={props.titleTestId} description={t(props.locale, 'connection.prompt.body')} descriptionTestId={testId('connection.prompt.body')} />
      <LoginView
        title={t(props.locale, 'state.unauthorized.title')}
        body={t(props.locale, 'state.unauthorized.body')}
        tokenLabel={t(props.locale, 'login.token.label')}
        tokenHelp={t(props.locale, 'login.token.help')}
        submitLabel={t(props.locale, 'login.submit')}
        logoutLabel={t(props.locale, 'login.logout')}
        error={props.authFailure === null ? undefined : loginErrorMessage(props.locale, props.authFailure)}
        busy={props.snapshot.auth.status === 'authenticating'}
        onSubmit={props.onLogin}
        onLogout={props.onLogout}
        testId={testId('auth.login')}
      />
    </div>
  );
}

function AuthenticatedSurface(props: ProductConnectionSurfaceProps): React.JSX.Element {
  const retryable = props.snapshot.connection === 'offline' || props.snapshot.connection === 'stale' || props.snapshot.connection === 'error' || props.snapshot.connection === 'unauthorized' || props.snapshot.connection === 'forbidden';
  return (
    <div className="screen-stack">
      <PageHeader className="connection-prompt" title={props.title} titleTestId={props.titleTestId} description={t(props.locale, 'connection.authenticated.body')} descriptionTestId={testId('connection.authenticated.body')} />
      {/* No test id: the sidebar's Connection details carries the one `connection-authenticated-detail`. */}
      <ErrorBanner tone="info" title={t(props.locale, 'connection.authenticated.title')} body={connectedDetail(props.locale, props.snapshot)} />
      {retryable ? <ErrorBanner title={t(props.locale, 'connection.error.title')} body={connectionErrorBody(props.locale, props.snapshot.connection)} action={<Button onClick={props.onRetry}>{t(props.locale, 'common.retry')}</Button>} testId={testId('connection.error.title')} /> : null}
    </div>
  );
}

function SchemaSurface(props: ProductConnectionSurfaceProps): React.JSX.Element {
  return (
    <div className="screen-stack">
      <PageHeader className="connection-prompt" title={props.title} titleTestId={props.titleTestId} />
      <SchemaMismatchView title={t(props.locale, 'state.schema_mismatch.title')} body={t(props.locale, 'state.schema_mismatch.body')} actionLabel={t(props.locale, 'common.reload')} onRecover={props.onRecoverSchema} />
    </div>
  );
}

export function connectedDetail(locale: Locale, snapshot: WebUiSnapshot): string {
  const bootstrap = snapshot.bootstrap;
  if (bootstrap === null) return t(locale, 'connection.prompt.detail');
  return t(locale, 'connection.authenticated.detail', {
    mode: serverModeLabel(locale, bootstrap.server.mode),
    version: bootstrap.server.build.version,
    status: connectionPhaseLabel(locale, snapshot.connection),
    count: snapshot.catalogSequence === null ? t(locale, 'connection.snapshot.pending') : String(snapshot.catalog.length),
    operations: snapshot.resourceFences.operationsSnapshot === null ? t(locale, 'connection.snapshot.pending') : String(snapshot.operations.size),
    sequence: snapshotSequence(locale, snapshot),
  });
}

function connectionErrorBody(locale: Locale, phase: ConnectionPhase): string {
  if (phase === 'offline') return t(locale, 'state.offline.body');
  if (phase === 'stale') return t(locale, 'connection.error.stale');
  if (phase === 'forbidden') return t(locale, 'connection.error.forbidden');
  if (phase === 'unauthorized') return t(locale, 'connection.error.unauthorized');
  return t(locale, 'connection.error.generic');
}

function loginErrorMessage(locale: Locale, failure: AuthFailure): string {
  if (failure === 'wrong-key') return t(locale, 'login.error.wrong_key');
  if (failure === 'offline') return t(locale, 'login.error.offline');
  if (failure === 'forbidden') return t(locale, 'login.error.forbidden');
  if (failure === 'schema') return t(locale, 'login.error.schema');
  return t(locale, 'login.error.generic');
}

export function lifecycleLabel(locale: Locale, state: CatalogEntry['lifecycle']['state']): string {
  const keys: Record<CatalogEntry['lifecycle']['state'], StringKey> = {
    unloaded: 'models.status.unloaded',
    loading: 'models.status.loading',
    ready: 'models.status.ready',
    draining: 'models.status.draining',
    unloading: 'models.status.unloading',
    failed: 'models.status.failed',
  };
  return t(locale, keys[state]);
}

function snapshotSequence(locale: Locale, snapshot: WebUiSnapshot): string {
  return String(snapshot.lastSequence ?? snapshot.catalogSequence ?? snapshot.resourceFences.operationsSnapshot ?? t(locale, 'connection.snapshot.pending'));
}
