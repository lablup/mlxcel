import React from 'react';
import { WebUiHttpError } from './api/client';
import type { CatalogEntry, ConnectionPhase, ModelId, ServerMode, WebUiSnapshot } from './api/types';
import { ValidationError } from './api/validation';
// The first bundle imports seam modules directly, not the primitives barrel (see primitives.tsx).
import { Button } from './design-system/common-adapters';
import { ErrorBanner } from './design-system/common-feedback';
import { PageHeader } from './design-system/common-layout';
import { LoginView, SchemaMismatchView } from './design-system/local-components';
import { formatTokensPerSecond } from './design-system/format';
import type { ShellConnectionItem } from './design-system/shell';
import type { ShellReachability, ShellThroughput } from './design-system/status-bar';
import type { Locale, StringKey } from './i18n/catalog';
import { t, testId } from './i18n/catalog';
import { compareByLoadedThenName, currentTokensPerSecond, isLoadedState, runtimeObservation, type RateBlocker } from './state/runtime';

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

// The loaded-state rules and the rate live with the shared runtime source (state/runtime.ts);
// they stay exported here for the callers that import them from this module.
export { compareByLoadedThenName, currentTokensPerSecond, isLoadedState };

/** The models the server holds right now (not the browser's selection), in status-bar order. */
export function loadedModels(snapshot: WebUiSnapshot): ReadonlyArray<CatalogEntry> {
  return snapshot.catalog.filter((entry) => isLoadedState(entry.lifecycle.state)).sort(compareByLoadedThenName);
}

/**
 * What opening a model from a status-bar item or the palette selects: the model while it is still in
 * the catalog, otherwise nothing, so Models opens with no detail dialog. The caller dispatches only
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

/**
 * The status bar's tokens-per-second item, from the shared runtime observation Activity reads
 * too (state/runtime.ts): the selected model, or the first running model when nothing is
 * selected. Nothing here selects a model or starts a request.
 */
export function shellThroughput(locale: Locale, snapshot: WebUiSnapshot): ShellThroughput {
  if (snapshot.auth.status !== 'authenticated' || snapshot.catalogSequence === null) return { state: 'hidden' };
  if (!snapshot.catalog.some((entry) => isLoadedState(entry.lifecycle.state))) return { state: 'hidden' };
  const label = t(locale, 'status.throughput.label');
  const observation = runtimeObservation(snapshot);
  const text = t(locale, 'status.throughput.unavailable');
  // Models run, but the browser chose one that does not: the bar never overrides the selection.
  if (!observation.running) return { state: 'unavailable', text, reason: t(locale, 'status.throughput.unobserved') };
  if (observation.blockers.length > 0) return { state: 'unavailable', text, reason: observation.blockers.map((blocker) => t(locale, BLOCKER_KEYS[blocker])).join(' ') };
  // Until two samples bracket a completed request, including before the first sample of a model just chosen.
  if (observation.tokensPerSecond === null) return { state: 'pending', label, text: t(locale, 'status.throughput.pending') };
  return { state: 'live', label, text: formatTokensPerSecond(observation.tokensPerSecond, locale), busy: observation.busy };
}

/** The localized reason for an endpoint that is off, in the words Activity uses. */
export const BLOCKER_KEYS: Readonly<Record<RateBlocker, StringKey>> = {
  'metrics-disabled': 'activity.reason.metrics_disabled',
  'slots-disabled': 'activity.slots_reason.disabled',
};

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
  const base = { kind, phase, text: t(locale, REACHABILITY_KEYS[kind]) };
  if (kind === 'live') return base;
  if (kind === 'signed-out' || kind === 'unauthorized') return { ...base, recovery: { label: t(locale, 'common.enter_key'), onRecover: recover.signIn } };
  if (phase === 'schema-mismatch') return { ...base, recovery: { label: t(locale, 'common.reload'), onRecover: recover.reload } };
  return { ...base, recovery: { label: t(locale, 'common.retry'), onRecover: recover.retry } };
}

/**
 * The connection details the status bar opens: the server's mode, version and state, what the
 * provider has read from it, and its internal identifiers. Null before bootstrap.
 */
export function connectionItems(locale: Locale, snapshot: WebUiSnapshot): ReadonlyArray<ShellConnectionItem> | null {
  const bootstrap = snapshot.bootstrap;
  if (bootstrap === null) return null;
  const unknown = t(locale, 'format.unknown');
  const pending = t(locale, 'connection.snapshot.pending');
  const instance = snapshot.serverInstanceId ?? bootstrap.server.server_instance_id;
  const sequence = snapshot.lastSequence ?? snapshot.catalogSequence ?? snapshot.resourceFences.operationsSnapshot;
  const item = (id: 'mode' | 'version' | 'phase' | 'models' | 'operations' | 'instance' | 'sequence', value: string): ShellConnectionItem => ({ id, label: t(locale, `connection.item.${id}`), value });
  return [
    item('mode', serverModeLabel(locale, bootstrap.server.mode)),
    item('version', bootstrap.server.build.version),
    item('phase', connectionPhaseLabel(locale, snapshot.connection)),
    item('models', snapshot.catalogSequence === null ? pending : String(snapshot.catalog.length)),
    item('operations', snapshot.resourceFences.operationsSnapshot === null ? pending : String(snapshot.operations.size)),
    item('instance', instance || unknown),
    item('sequence', sequence === null ? unknown : String(sequence)),
  ];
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
  /** The session that was open here ended on the server's side; false on a first visit and after Clear key. */
  readonly sessionEnded?: boolean;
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
    <LoginView
      title={t(props.locale, 'login.title')}
      titleTestId={testId('login.title')}
      tokenLabel={t(props.locale, 'login.token.label')}
      tokenHelp={t(props.locale, 'login.token.help')} showTokenLabel={t(props.locale, 'login.token.show')} hideTokenLabel={t(props.locale, 'login.token.hide')}
      submitLabel={t(props.locale, 'login.submit')}
      logoutLabel={t(props.locale, 'login.logout')}
      notice={props.sessionEnded && props.authFailure === null ? t(props.locale, 'login.session_ended') : undefined}
      error={props.authFailure === null ? undefined : loginErrorMessage(props.locale, props.authFailure)}
      busy={props.snapshot.auth.status === 'authenticating'}
      onSubmit={props.onLogin}
      onLogout={props.onLogout}
      testId={testId('auth.login')}
    />
  );
}

// A signed-in session whose route has nothing to show: the server refused the session.
function AuthenticatedSurface(props: ProductConnectionSurfaceProps): React.JSX.Element {
  return (
    <div className="screen-stack">
      <PageHeader title={props.title} titleTestId={props.titleTestId} />
      <ErrorBanner title={t(props.locale, 'connection.error.title')} body={connectionErrorBody(props.locale, props.snapshot.connection)} action={<Button onClick={props.onRetry}>{t(props.locale, 'common.retry')}</Button>} testId={testId('connection.error.title')} />
    </div>
  );
}

function SchemaSurface(props: ProductConnectionSurfaceProps): React.JSX.Element {
  return (
    <div className="screen-stack">
      <PageHeader title={props.title} titleTestId={props.titleTestId} />
      <SchemaMismatchView title={t(props.locale, 'state.schema_mismatch.title')} body={t(props.locale, 'state.schema_mismatch.body')} actionLabel={t(props.locale, 'common.reload')} onRecover={props.onRecoverSchema} />
    </div>
  );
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
