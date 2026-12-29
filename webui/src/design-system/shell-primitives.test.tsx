// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The shell and shared primitives rebuilt in #3520: the status bar's states, the notice store,
// the sized Dialog and its shared confirmation, button feedback, the fixed verb table, the data
// display primitives and timestamps.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ACTION_VERBS, ActionButton, Button, CountBadge, Dialog, EmptyState, NoticeBanner, PageHeader, StatCardRow, StatSummary, Timestamp, actionVerb, dismissNotice, notify, useButtonFeedback, useConfirm, useTabStrip, type ConfirmRequest } from './primitives';
import { clearNotices, useNotices } from './notices';
import { formatExactTime, formatRelativeTime } from './format';
import { DEFAULT_APPEARANCE, APPEARANCE_STORAGE_KEY, loadAppearance, saveAppearance } from './preferences';
import { STATUS_BAR_MODEL_LIMIT, StatusBar, statusBarState, type ShellLoadedModel, type ShellReachability, type StatusBarStrings } from './status-bar';
import { t } from '../i18n/catalog';

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); this.dispatchEvent(new Event('close')); };
  host = document.createElement('div'); document.body.append(host); root = createRoot(host);
});
afterEach(() => { act(() => root.unmount()); host.remove(); clearNotices(); localStorage.clear(); vi.useRealTimers(); vi.unstubAllGlobals(); });
const node = <T extends HTMLElement>(testId: string): T => { const element = document.querySelector<T>(`[data-testid="${testId}"]`); if (!element) throw new Error(`Missing ${testId}`); return element; };

const strings = (models: ReadonlyArray<ShellLoadedModel> | null, action?: () => void): StatusBarStrings => ({
  label: 'Status bar', modelsLabel: 'Running models',
  modelsStatus: models === null ? { text: 'Running models unknown', testId: 'toolbar-loaded-unknown' } : models.length === 0 ? { text: 'No running model', testId: 'toolbar-loaded-none', action: action ? { label: 'Open Models', onAction: action } : undefined } : null,
  count: `${models?.length ?? 0} running`, countTestId: 'toolbar-loaded-count', more: '+1', moreLabel: '+1, show all running models', moreTestId: 'toolbar-loaded-more',
});
const live: ShellReachability = { kind: 'live', phase: 'streaming', text: 'Server reachable' };
const running = (count: number): ShellLoadedModel[] => Array.from({ length: count }, (_, index) => ({ id: `mdl_${index}`, name: `model-${index}`, state: 'ready', stateLabel: 'Ready' }));

describe('status bar', () => {
  it('maps reachability, the running models and the rate onto the eight async states', () => {
    expect(statusBarState('live', running(1), 'live')).toBe('ready');
    expect(statusBarState('live', running(1), 'pending')).toBe('ready');
    expect(statusBarState('live', running(1), 'unavailable')).toBe('partial');
    expect(statusBarState('live', [], 'hidden')).toBe('empty');
    expect(statusBarState('live', null, 'hidden')).toBe('loading');
    expect(statusBarState('connecting', null, 'hidden')).toBe('loading');
    expect(statusBarState('signed-out', null, 'hidden')).toBe('unauthorized');
    expect(statusBarState('unauthorized', running(1), 'live')).toBe('unauthorized');
    expect(statusBarState('offline', running(1), 'live')).toBe('offline');
    expect(statusBarState('stale', running(1), 'live')).toBe('stale');
    expect(statusBarState('error', [], 'hidden')).toBe('error');
  });

  it('names each running model by its visible text, folds the rest into +n and opens a model without any other action', () => {
    const onOpenModel = vi.fn();
    const onMore = vi.fn();
    const models = running(STATUS_BAR_MODEL_LIMIT + 1);
    act(() => root.render(<StatusBar strings={strings(models)} models={models} throughput={{ state: 'live', text: '39.4 tokens/s', busy: true, label: 'Tokens per second' }} reachability={live} onOpenModel={onOpenModel} onMore={onMore} />));
    const bar = node('status-bar');
    expect(bar.tagName).toBe('FOOTER');
    expect(bar.dataset.state).toBe('ready');
    expect(bar.dataset.primary).toBe('models');
    const items = Array.from(bar.querySelectorAll<HTMLButtonElement>('[data-testid="toolbar-loaded-chip"]'));
    expect(items).toHaveLength(STATUS_BAR_MODEL_LIMIT);
    // The accessible name is the visible text: the name and the lifecycle label (WCAG 2.5.3).
    expect(items[0].getAttribute('aria-label') ?? items[0].textContent).toBe('model-0 Ready');
    expect(items[0].textContent).toBe('model-0 Ready');
    act(() => items[1].click());
    expect(onOpenModel).toHaveBeenCalledExactlyOnceWith('mdl_1');
    const more = node<HTMLButtonElement>('toolbar-loaded-more');
    expect(more.getAttribute('aria-label')).toBe('+1, show all running models');
    act(() => more.click());
    expect(onMore).toHaveBeenCalledOnce();
    const rate = node('status-bar-throughput');
    expect(rate.textContent).toBe('39.4 tokens/s');
    expect(rate.dataset.busy).toBe('true');
    expect(node('status-bar-reachability').textContent).toBe('Server reachable');
    expect(document.querySelector('[data-testid="status-bar-recover"]')).toBeNull();
    // Without connection details to open, the server state is plain text; with them it is the button that opens them.
    expect(document.querySelector('[data-testid="status-bar-connection"]')).toBeNull();
    const onConnection = vi.fn();
    act(() => root.render(<StatusBar strings={strings(models)} models={models} throughput={{ state: 'hidden' }} reachability={live} onOpenModel={onOpenModel} onMore={onMore} onConnection={onConnection} />));
    const connection = node<HTMLButtonElement>('status-bar-connection');
    expect(node('status-bar-reachability').contains(connection)).toBe(true);
    expect(connection.getAttribute('aria-label') ?? connection.textContent).toContain('Server reachable');
    act(() => connection.click());
    expect(onConnection).toHaveBeenCalledOnce();
  });

  it('gives every non-ready state a recovery action with a test id', () => {
    const recover = vi.fn();
    const open = vi.fn();
    act(() => root.render(<StatusBar strings={strings(null)} models={null} throughput={{ state: 'hidden' }} reachability={{ kind: 'offline', phase: 'offline', text: 'Server unreachable', recovery: { label: 'Retry', onRecover: recover } }} onOpenModel={() => undefined} onMore={() => undefined} />));
    expect(node('status-bar').dataset.state).toBe('offline');
    expect(node('status-bar').dataset.primary).toBe('reachability');
    expect(node('toolbar-loaded-unknown').textContent).toBe('Running models unknown');
    expect(document.querySelector('[data-testid="status-bar-throughput"]')).toBeNull();
    act(() => node<HTMLButtonElement>('status-bar-recover').click());
    expect(recover).toHaveBeenCalledOnce();
    act(() => root.render(<StatusBar strings={strings([], open)} models={[]} throughput={{ state: 'hidden' }} reachability={live} onOpenModel={() => undefined} onMore={() => undefined} />));
    expect(node('status-bar').dataset.state).toBe('empty');
    act(() => node<HTMLButtonElement>('status-bar-models-action').click());
    expect(open).toHaveBeenCalledOnce();
    // Without the metrics or the slots endpoint the bar shows reachability and running models only, and says why.
    act(() => root.render(<StatusBar strings={strings(running(1))} models={running(1)} throughput={{ state: 'unavailable', reason: 'Metrics are off. Restart the server with --metrics.', text: 'tokens/s unavailable' }} reachability={live} onOpenModel={() => undefined} onMore={() => undefined} />));
    expect(node('status-bar').dataset.state).toBe('partial');
    const reason = node<HTMLButtonElement>('status-bar-throughput-reason');
    // The words are on screen and are the control's name; the reason is its description.
    expect(reason.textContent).toBe('tokens/s unavailable');
    expect(reason.getAttribute('aria-label')).toBeNull();
    const described = (reason.getAttribute('aria-describedby') ?? '').split(' ').map((id) => document.getElementById(id)?.textContent).join(' ');
    expect(described).toContain('Restart the server with --metrics');
    // No figure stands beside them.
    expect(node('status-bar-throughput').textContent).not.toMatch(/\d/);
  });
});

describe('notice store', () => {
  function Probe(): React.JSX.Element { return <ul>{useNotices().map((notice) => <li key={notice.key} data-tone={notice.tone ?? 'info'}>{notice.title}</li>)}</ul>; }
  const titles = (): (string | null)[] => Array.from(host.querySelectorAll('li')).map((item) => item.textContent);

  it('adds oldest first, updates an entry in place under its key, and dismisses', () => {
    act(() => root.render(<Probe />));
    act(() => { notify({ key: 'a', title: 'Preparing alpha', progress: 'indeterminate' }); notify({ key: 'b', title: 'Second' }); });
    expect(titles()).toEqual(['Preparing alpha', 'Second']);
    act(() => notify({ key: 'a', title: 'alpha is running', tone: 'success', duration: 6 }));
    expect(titles()).toEqual(['alpha is running', 'Second']);
    expect(host.querySelector('li')?.dataset.tone).toBe('success');
    act(() => dismissNotice('a'));
    expect(titles()).toEqual(['Second']);
    act(() => dismissNotice('missing'));
    expect(titles()).toEqual(['Second']);
    act(() => clearNotices());
    expect(titles()).toEqual([]);
  });
});

describe('Dialog', () => {
  function Tabbed(props: { size?: 'small' | 'medium' | 'large' | 'fullscreen' }): React.JSX.Element {
    const [active, setActive] = React.useState('one');
    const strip = useTabStrip({ tabs: [{ id: 'one', label: 'One' }, { id: 'two', label: 'Two' }], active, onChange: setActive, label: 'Sections' });
    return <Dialog open title="Sized" size={props.size} onClose={() => undefined} testId="sized" closeLabel="Close" tabs={strip} footer={<Button>Apply</Button>}><p>{active}</p></Dialog>;
  }

  it('renders the size, the tab strip between the title and the body, and the body and footer slots', () => {
    act(() => root.render(<Tabbed size="large" />));
    const dialog = node<HTMLDialogElement>('sized');
    expect(dialog.dataset.size).toBe('large');
    expect(Array.from(dialog.children).map((child) => child.className)).toEqual(['ds-dialog__header', 'ds-dialog__tabs', 'ds-dialog__body', 'ds-dialog__footer']);
    const body = dialog.querySelector<HTMLElement>('.ds-dialog__body');
    expect(body?.getAttribute('role')).toBe('tabpanel');
    const labelledBy = body?.getAttribute('aria-labelledby') ?? '';
    expect(document.getElementById(labelledBy)?.getAttribute('role')).toBe('tab');
    expect(document.getElementById(labelledBy)?.getAttribute('aria-controls')).toBe(body?.id);
    expect(dialog.querySelector('.ds-dialog__footer')?.textContent).toBe('Apply');
    act(() => dialog.querySelectorAll<HTMLElement>('[role="tab"]')[1].click());
    expect(body?.textContent).toBe('two');
    expect(document.getElementById(body?.getAttribute('aria-labelledby') ?? '')?.getAttribute('data-tab-value')).toBe('two');
  });

  it('defaults to medium, and a dialog without tabs or footer renders neither slot', () => {
    act(() => root.render(<Dialog open title="Plain" onClose={() => undefined} testId="plain"><p>Body</p></Dialog>));
    const dialog = node<HTMLDialogElement>('plain');
    expect(dialog.dataset.size).toBe('medium');
    expect(Array.from(dialog.children).map((child) => child.className)).toEqual(['ds-dialog__header', 'ds-dialog__body']);
    expect(dialog.querySelector('.ds-dialog__body')?.hasAttribute('role')).toBe(false);
  });
});

describe('useConfirm', () => {
  const request: ConfirmRequest = { title: 'Remove this?', body: 'It is removed from this page.', confirmLabel: 'Remove', cancelLabel: 'Cancel', closeLabel: 'Close', testId: 'ask' };
  let answers: boolean[] = [];
  function Owner(): React.JSX.Element {
    const confirmation = useConfirm();
    return <><button data-testid="ask-open" onClick={() => { void confirmation.ask(request).then((answer) => answers.push(answer)); }}>Open</button>{confirmation.dialog}</>;
  }
  beforeEach(() => { answers = []; });

  it('resolves true on confirm and false on Cancel, the close button and Escape', async () => {
    act(() => root.render(<Owner />));
    expect(document.querySelector('[data-testid="ask"]')).toBeNull();
    for (const [control, expected] of [['ask-confirm', true], ['ask-cancel', false]] as const) {
      act(() => node('ask-open').click());
      expect(node<HTMLDialogElement>('ask').open).toBe(true);
      expect(node('ask').dataset.size).toBe('small');
      expect(node('ask-confirm').className).toContain('ds-button-danger');
      await act(async () => node(control).click());
      expect(answers.at(-1)).toBe(expected);
      expect(node<HTMLDialogElement>('ask').open).toBe(false);
    }
    act(() => node('ask-open').click());
    await act(async () => node<HTMLDialogElement>('ask').close());
    expect(answers).toEqual([true, false, false]);
  });

  it('resolves a pending question as false when a second one replaces it or the owner unmounts', async () => {
    act(() => root.render(<Owner />));
    act(() => node('ask-open').click());
    await act(async () => node('ask-open').click());
    expect(answers).toEqual([false]);
    await act(async () => root.render(<p>gone</p>));
    expect(answers).toEqual([false, false]);
  });
});

describe('button feedback and the fixed verbs', () => {
  function Saver(props: { fail?: boolean }): React.JSX.Element {
    const feedback = useButtonFeedback(() => new Promise<void>((resolve, reject) => window.setTimeout(() => (props.fail ? reject(new Error('no')) : resolve()), 100)), 500);
    return <Button feedback={feedback.feedback} feedbackLabel={props.fail ? 'Failed' : 'Done'} onClick={feedback.run} data-testid="save">Save</Button>;
  }

  it.each([[false, 'success', 'Done', 'lucide-check'], [true, 'error', 'Failed', 'lucide-x']] as const)('shows a spinner, then a check or a cross, then returns to rest (fail=%s)', async (fail, settled, announced, glyph) => {
    vi.useFakeTimers();
    act(() => root.render(<Saver fail={fail} />));
    const button = node<HTMLButtonElement>('save');
    expect(button.hasAttribute('data-feedback')).toBe(false);
    const announcement = (): string | null | undefined => button.nextElementSibling?.matches('.sr-only[role="status"]') ? button.nextElementSibling.textContent : undefined;
    expect(announcement()).toBe('');
    await act(async () => { button.click(); await Promise.resolve(); });
    expect(button.dataset.feedback).toBe('pending');
    expect(button.getAttribute('aria-busy')).toBe('true');
    // A second activation while pending starts nothing.
    await act(async () => { button.click(); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(110); });
    expect(button.dataset.feedback).toBe(settled);
    expect(button.querySelector('svg')?.classList.contains(glyph)).toBe(true);
    expect(announcement()).toBe(announced);
    expect(button.textContent).toBe('Save');
    await act(async () => { await vi.advanceTimersByTimeAsync(510); });
    expect(button.hasAttribute('data-feedback')).toBe(false);
    expect(button.querySelector('svg')).toBeNull();
  });

  it('names destructive and stop actions from one table, with a square for Stop and a trash can for Delete', () => {
    expect((['stop', 'delete', 'remove', 'disconnect', 'cancel'] as const).map((verb) => [actionVerb('en', verb), actionVerb('ko', verb)])).toEqual([['Stop', '중지'], ['Delete', '삭제'], ['Remove', '제거'], ['Disconnect', '연결 해제'], ['Cancel', '취소']]);
    expect(ACTION_VERBS.stop.icon).toBe('stop');
    expect(ACTION_VERBS.delete.icon).toBe('trash');
    act(() => root.render(<><ActionButton verb="stop" locale="ko" data-testid="stop" /><ActionButton verb="delete" locale="en" aria-label="Delete alpha" data-testid="delete" /><ActionButton verb="cancel" locale="en" data-testid="cancel" /></>));
    expect(node('stop').textContent).toBe('중지');
    expect(node('stop').querySelector('svg')?.classList.contains('lucide-square')).toBe(true);
    expect(node('stop').className).toContain('ds-button-secondary');
    expect(node('delete').getAttribute('aria-label')).toBe('Delete alpha');
    expect(node('delete').textContent).toBe('Delete');
    expect(node('delete').className).toContain('ds-button-danger');
    expect(node('delete').querySelector('svg')?.classList.contains('lucide-trash')).toBe(true);
    expect(node('cancel').querySelector('svg')).toBeNull();
  });
});

describe('notices, figures and time', () => {
  it('renders a notice banner as a polite status with its action, and an empty state with one icon, a title, one line and the action', () => {
    act(() => root.render(<><NoticeBanner tone="warning" title="Restart needed" body="Running models stop." action={<Button>Restart</Button>} testId="notice" /><EmptyState title="No models" body="Add one to begin." icon="chat" action={<Button tone="primary">Add model</Button>} testId="empty" /></>));
    const notice = node('notice');
    expect(notice.dataset.tone).toBe('warning');
    expect(notice.textContent).toContain('Restart needed');
    expect(notice.textContent).toContain('Running models stop.');
    expect(notice.querySelector('button')?.textContent).toBe('Restart');
    expect(notice.querySelector('[role="alert"]')).toBeNull();
    const empty = node('empty');
    expect(empty.querySelectorAll('svg')).toHaveLength(1);
    expect(empty.querySelector('svg')?.classList.contains('ds-empty__icon')).toBe(true);
    expect(empty.querySelector('h2')?.textContent).toBe('No models');
    expect(empty.querySelectorAll('button')).toHaveLength(1);
  });

  it('shows a count as a named pill, caps it, and hides zero', () => {
    act(() => root.render(<p><CountBadge count={12} label="12 conversations" testId="count" /><CountBadge count={128} label="128 conversations" testId="capped" /><CountBadge count={0} label="none" testId="zero" /></p>));
    expect(node('count').textContent).toBe('12');
    expect(node('count').getAttribute('aria-label')).toBe('12 conversations');
    expect(node('capped').textContent).toBe('99+');
    expect(document.querySelector('[data-testid="zero"]')).toBeNull();
  });

  it('renders the stat summary as one named line and the stat-card row as a named group', () => {
    act(() => root.render(<><StatSummary label="Model counts" testId="summary" items={[{ value: '12', label: 'models' }, { value: '2', label: 'running' }]} /><StatCardRow label="Measurements" testId="row"><span>tile</span></StatCardRow></>));
    expect(node('summary').tagName).toBe('P');
    expect(node('summary').getAttribute('aria-label')).toBe('Model counts');
    expect(Array.from(node('summary').querySelectorAll('.ds-stat-summary__item')).map((item) => item.textContent)).toEqual(['12 models', '2 running']);
    expect(node('row').getAttribute('role')).toBe('group');
    expect(node('row').getAttribute('aria-label')).toBe('Measurements');
  });

  it('formats a timestamp in the relative list form and the exact form, in both locales', () => {
    const now = Date.UTC(2026, 10, 29, 9, 30, 0);
    expect(formatRelativeTime(new Date(now - 20_000), now, 'en')).toBe(t('en', 'time.now'));
    expect(formatRelativeTime(new Date(now - 5 * 60_000), now, 'en')).toBe('5 minutes ago');
    expect(formatRelativeTime(new Date(now - 26 * 3_600_000), now, 'en')).toBe('1 day ago');
    expect(formatRelativeTime(new Date(now - 5 * 60_000), now, 'ko')).toBe('5분 전');
    expect(formatRelativeTime(new Date(Number.NaN), now, 'en')).toBe(t('en', 'format.unknown'));
    expect(formatExactTime(new Date(Number.NaN), 'ko')).toBe(t('ko', 'format.unknown'));
    expect(formatExactTime(new Date(now), 'en')).toMatch(/2026/);
    act(() => root.render(<><Timestamp value={now - 5 * 60_000} now={now} locale="en" testId="relative" /><Timestamp value={now} locale="en" form="exact" testId="exact" /></>));
    expect(node('relative').tagName).toBe('TIME');
    expect(node('relative').textContent).toBe('5 minutes ago');
    expect(node('relative').getAttribute('datetime')).toBe(new Date(now - 5 * 60_000).toISOString());
    expect(node('relative').title).toBe(formatExactTime(new Date(now - 5 * 60_000), 'en'));
    expect(node('exact').textContent).toBe(formatExactTime(new Date(now), 'en'));
    expect(node('exact').hasAttribute('title')).toBe(false);
  });
});

describe('PageHeader outside a shell', () => {
  it('renders the title, the actions, the description and the error in place', () => {
    const retry = vi.fn();
    act(() => root.render(<PageHeader title="Route" titleTestId="route-title" description="One line." descriptionTestId="route-description" actions={<button type="button">Act</button>} error="Stale" errorDetail="server restarted" errorTestId="route-error" onRetry={retry} retryLabel="Refresh" />));
    expect(node('route-title').tagName).toBe('H1');
    expect(node('route-title').closest('.ds-page-header-bar')).not.toBeNull();
    expect(host.querySelector('.ds-header-actions__items')?.textContent).toBe('Act');
    expect(host.querySelector('[data-testid="header-more"]')).toBeNull();
    expect(node('route-description').textContent).toBe('One line.');
    expect(node('route-error').getAttribute('role')).toBe('alert');
    expect(node('route-error').querySelector('.ds-page-error__detail')?.textContent).toBe('server restarted');
    act(() => node('route-error').querySelector<HTMLButtonElement>('button')?.click());
    expect(retry).toHaveBeenCalledOnce();
  });
});

describe('sidebar collapse preference', () => {
  it('defaults to expanded, reads appearance stored before the field existed as expanded, and round-trips', () => {
    expect(DEFAULT_APPEARANCE.sidebarCollapsed).toBe(false);
    localStorage.setItem(APPEARANCE_STORAGE_KEY, JSON.stringify({ themeFamily: 'glass', colorScheme: 'dark' }));
    expect(loadAppearance().sidebarCollapsed).toBe(false);
    localStorage.setItem(APPEARANCE_STORAGE_KEY, JSON.stringify({ sidebarCollapsed: 'yes' }));
    expect(loadAppearance().sidebarCollapsed).toBe(false);
    saveAppearance({ ...DEFAULT_APPEARANCE, sidebarCollapsed: true });
    expect(loadAppearance()).toMatchObject({ sidebarCollapsed: true, themeFamily: 'mlxcel' });
  });
});
