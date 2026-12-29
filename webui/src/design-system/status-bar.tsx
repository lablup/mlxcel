// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The shell's bottom status bar: the models the server is running, the current tokens per
// second and the server's reachability. App hands it plain data, derived from the runtime source Activity reads too (state/runtime.ts: the
// catalog's lifecycle states, the observed model's runtime samples and their slots), so the bar
// imports neither the provider nor the catalog and starts no timer of its own. Part of the first
// bundle: no package import.
import React from 'react';
import { Button, StatusBadge } from './common-adapters';
import { Icon } from './icons';
import { Tooltip } from './common-overlays';
import type { ConnectionPhase, ModelId, ModelLifecycleState } from '../api/types';

/** A model the server holds, as the status bar shows it. */
export interface ShellLoadedModel {
  readonly id: ModelId;
  readonly name: string;
  readonly state: ModelLifecycleState;
  /** The localized lifecycle label for `state`. */
  readonly stateLabel: string;
}

/**
 * The tokens-per-second item.
 * - `live`: a measured rate; `busy` while a slot is decoding.
 * - `pending`: the endpoints are on and nothing has been measured yet, including before the
 *   first sample of a model just observed.
 * - `unavailable`: the server runs without the metrics or the slots endpoint, or the browser
 *   selected a model the server is not running; the bar then shows reachability and running
 *   models only, and `reason` says why on hover and focus.
 * - `hidden`: nothing to say (signed out, or no model is running).
 */
export type ShellThroughput =
  | { readonly state: 'live'; readonly text: string; readonly busy: boolean; readonly label: string }
  | { readonly state: 'pending'; readonly text: string; readonly label: string }
  | { readonly state: 'unavailable'; readonly reason: string; readonly label: string }
  | { readonly state: 'hidden' };

export type ReachabilityKind = 'live' | 'connecting' | 'signed-out' | 'offline' | 'stale' | 'unauthorized' | 'error';

/** Server reachability, with the one recovery action its state offers. */
export interface ShellReachability {
  readonly kind: ReachabilityKind;
  /** The connection phase, which colors the dot. */
  readonly phase: ConnectionPhase;
  /** The localized reachability, visible beside the dot. */
  readonly text: string;
  /** Retry (connecting, offline, stale, error), the session-key form (signed out, key rejected) or Reload; absent while the server is reachable. */
  readonly recovery?: { readonly label: string; readonly onRecover: () => void };
}

export interface StatusBarStrings {
  readonly label: string;
  readonly modelsLabel: string;
  /** Null: the count is known and at least one model runs. */
  readonly modelsStatus: { readonly text: string; readonly testId: string; readonly action?: { readonly label: string; readonly onAction: () => void } } | null;
  readonly count: string;
  readonly countTestId: string;
  readonly more: string;
  readonly moreLabel: string;
  readonly moreTestId: string;
}

/** Running models shown before the rest collapse into a "+n" item that opens the command palette. */
export const STATUS_BAR_MODEL_LIMIT = 3;

export type StatusBarState = 'loading' | 'ready' | 'empty' | 'partial' | 'stale' | 'offline' | 'unauthorized' | 'error';

/**
 * The bar's async state, as `data-state` on the bar. Every non-ready one has a recovery action
 * with a test id: Retry or the session-key form on the reachability item
 * (`status-bar-recover`), Open Models while nothing runs (`status-bar-models-action`), and the
 * reason behind a missing rate (`status-bar-throughput-reason`), which names the flag to restart
 * the server with or the model to open.
 */
export function statusBarState(reachability: ReachabilityKind, models: ReadonlyArray<ShellLoadedModel> | null, throughput: ShellThroughput['state']): StatusBarState {
  if (reachability === 'offline' || reachability === 'stale' || reachability === 'error') return reachability;
  if (reachability === 'unauthorized' || reachability === 'signed-out') return 'unauthorized';
  // App derives `connecting` whenever a signed-in session does not know the models yet, so `loading` always carries Retry.
  if (reachability === 'connecting' || models === null) return 'loading';
  if (models.length === 0) return 'empty';
  return throughput === 'unavailable' ? 'partial' : 'ready';
}

export interface StatusBarProps {
  readonly strings: StatusBarStrings;
  /** `null` when the shell has not read the server's models (signed out, or no catalog snapshot yet). */
  readonly models: ReadonlyArray<ShellLoadedModel> | null;
  readonly throughput: ShellThroughput;
  readonly reachability: ShellReachability;
  readonly onOpenModel: (id: ModelId) => void;
  readonly onMore: () => void;
  /** Opens the connection details (version, mode, identifiers); absent before the server has answered. */
  readonly onConnection?: () => void;
}

// A running model's accessible name is its visible text (name and lifecycle), so it takes no
// aria-label (WCAG 2.5.3). It only selects and inspects; it never runs or stops a model. A
// model that is starting is this one item, with its lifecycle label, plus one notification
// entry (app.tsx), never a floating card.
export function StatusBar(props: StatusBarProps): React.JSX.Element {
  const models = props.models ?? [];
  const shown = models.slice(0, STATUS_BAR_MODEL_LIMIT);
  const hidden = models.length - shown.length;
  const state = statusBarState(props.reachability.kind, props.models, props.throughput.state);
  const status = props.strings.modelsStatus;
  // Below 1024 px the bar shows one item: the reachability while the server is not live (it
  // carries the recovery action), otherwise the running models.
  const primary = props.reachability.kind === 'live' && props.models !== null ? 'models' : 'reachability';
  const connection = <><span className="connection-dot" data-state={props.reachability.phase} aria-hidden="true" /><span className="status-text">{props.reachability.text}</span></>;
  return (
    <footer className="app-status-bar material-glass" aria-label={props.strings.label} data-testid="status-bar" data-state={state} data-primary={primary}>
      <div className="status-models" role="group" aria-label={props.strings.modelsLabel} data-testid="toolbar-loaded" onFocus={revealFocusedItem}>
        {status !== null ? <>
          <span className="status-text" data-testid={status.testId}>{status.text}</span>
          {status.action ? <Button tone="ghost" className="status-action" data-testid="status-bar-models-action" onClick={status.action.onAction}>{status.action.label}</Button> : null}
        </> : <>
          <span className="status-text" data-testid={props.strings.countTestId}>{props.strings.count}</span>
          {shown.map((model) => (
            <Button key={model.id} tone="ghost" className="status-model" title={model.name} data-testid="toolbar-loaded-chip" data-lifecycle={model.state} onClick={() => props.onOpenModel(model.id)}>
              <span className="status-model-content">
                <span className="truncate">{model.name}</span>{' '}
                <StatusBadge state={model.state} appearance="inline">{model.stateLabel}</StatusBadge>
              </span>
            </Button>
          ))}
          {hidden > 0 ? <Button tone="ghost" className="status-model status-model-more" aria-label={props.strings.moreLabel} data-testid={props.strings.moreTestId} onClick={props.onMore}>{props.strings.more}</Button> : null}
        </>}
      </div>
      <Throughput throughput={props.throughput} />
      <div className="status-reachability" data-state={props.reachability.phase} data-testid="status-bar-reachability">
        {props.onConnection
          ? <Button tone="ghost" className="status-action status-connection" aria-haspopup="dialog" data-testid="status-bar-connection" onClick={props.onConnection}><span className="status-connection-content">{connection}</span></Button>
          : connection}
        {props.reachability.recovery ? <Button tone="ghost" className="status-action" data-testid="status-bar-recover" onClick={props.reachability.recovery.onRecover}>{props.reachability.recovery.label}</Button> : null}
      </div>
    </footer>
  );
}

function Throughput(props: { throughput: ShellThroughput }): React.JSX.Element | null {
  const throughput = props.throughput;
  if (throughput.state === 'hidden') return null;
  if (throughput.state === 'unavailable') {
    // The reason is a tooltip on a focusable control, so keyboard and touch reach it too.
    return <div className="status-throughput" data-state="unavailable" data-testid="status-bar-throughput">
      <Tooltip content={throughput.reason}><Button tone="ghost" className="status-action status-info" aria-label={throughput.label} data-testid="status-bar-throughput-reason"><Icon name="info" /></Button></Tooltip>
    </div>;
  }
  return <div className="status-throughput" data-state={throughput.state} data-busy={throughput.state === 'live' && throughput.busy ? 'true' : undefined} data-testid="status-bar-throughput" title={throughput.label}>
    <span className="status-text">{throughput.text}</span>
  </div>;
}

// Below 1024 px a long row of running models scrolls sideways inside the bar. Chromium's own focus
// scrolling leaves an element that is already partly visible where it is, so a keyboard-focused
// item half past the edge stays clipped; scroll it fully into view. Pointer focus is left
// alone, so an item never moves between mousedown and mouseup.
function revealFocusedItem(event: React.FocusEvent<HTMLDivElement>): void {
  const target = event.target;
  if (target instanceof HTMLElement && typeof target.scrollIntoView === 'function' && target.matches(':focus-visible')) target.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}
