import React, { useEffect, useMemo, useRef, useState } from 'react';
// The first bundle imports seam modules directly, not the primitives barrel (see primitives.tsx).
import { IconButton } from './common-adapters';
import { SHELL_COMPACT_QUERY, ShellFrame, ShellMenuToggle, ShellNavItem, ShellNavSheet, ShellSideNav } from './common-app-shell';
import { PageLayout } from './common-layout';
import { PageHeaderSlotContext, type PageHeaderSlot } from './shell-header';
import { STATUS_BAR_MODEL_LIMIT, StatusBar, type ShellLoadedModel, type ShellReachability, type ShellThroughput, type StatusBarStrings } from './status-bar';
import type { StringKey, Locale } from '../i18n/catalog';
import type { ConnectionPhase, ModelId } from '../api/types';
import { t, testId } from '../i18n/catalog';

export type { ShellLoadedModel, ShellReachability, ShellThroughput } from './status-bar';

export type RouteId = 'models' | 'chat' | 'activity' | 'settings' | 'gallery';

type NavItem = { id: RouteId; key: StringKey; icon: 'models' | 'chat' | 'activity' | 'settings' | 'gallery' };

export const navItems: NavItem[] = [
  { id: 'models', key: 'nav.models', icon: 'models' },
  { id: 'chat', key: 'nav.chat', icon: 'chat' },
  { id: 'activity', key: 'nav.activity', icon: 'activity' },
  { id: 'settings', key: 'nav.settings', icon: 'settings' },
];

/** The sidebar footer: the connection summary, plus internal identifiers kept in a collapsed disclosure (null before bootstrap). */
export interface ShellConnection {
  readonly label: string;
  readonly state: ConnectionPhase;
  readonly details: { readonly instance: string; readonly sequence: string } | null;
  /** The provider summary (backend, build, phase, catalog and operation counts, snapshot); shown only inside the disclosure. */
  readonly summary?: string | null;
}

/** One keyboard shortcut as the help dialog lists it. `keys` are symbols, not translated. */
export interface GlobalShortcut {
  readonly id: 'command' | 'new-chat' | 'send' | 'escape' | 'navigate' | 'help';
  readonly keys: ReadonlyArray<string>;
  readonly separator: '+' | '/';
  readonly key: StringKey;
}

/**
 * The single source for the help dialog. Cmd/Ctrl+K, Cmd/Ctrl+N and ? are handled by
 * AppShell below; Cmd/Ctrl+Enter (and Cmd/Ctrl+N again) by the chat composer; Esc by
 * Dialog and the navigation sheet; [ and ] by the sidebar. Add an entry here when a handler changes.
 */
export const globalShortcuts: ReadonlyArray<GlobalShortcut> = [
  { id: 'command', keys: ['⌘/Ctrl', 'K'], separator: '+', key: 'help.shortcut.command' },
  { id: 'new-chat', keys: ['⌘/Ctrl', 'N'], separator: '+', key: 'help.shortcut.new_chat' },
  { id: 'send', keys: ['⌘/Ctrl', 'Enter'], separator: '+', key: 'help.shortcut.send' },
  { id: 'escape', keys: ['Esc'], separator: '+', key: 'help.shortcut.escape' },
  { id: 'navigate', keys: ['[', ']'], separator: '/', key: 'help.shortcut.navigate' },
  { id: 'help', keys: ['?'], separator: '+', key: 'help.shortcut.help' },
];

export interface AppShellProps {
  readonly locale: Locale;
  readonly route: RouteId;
  readonly onRouteChange: (route: RouteId) => void;
  readonly onCommand: () => void;
  readonly onHelp: () => void;
  /** Cmd/Ctrl+N outside edit fields and dialogs. */
  readonly onNewChat: () => void;
  /** A running model in the status bar was activated; App selects it and opens Models. */
  readonly onOpenModel: (id: ModelId) => void;
  readonly children: React.ReactNode;
  /**
   * The server's running models in display order (never the browser's selection). `null` means
   * the shell does not know them (signed out, or no catalog snapshot yet), and the status bar says
   * so instead of claiming that nothing is running; an empty array means none is running.
   */
  readonly loadedModels: ReadonlyArray<ShellLoadedModel> | null;
  readonly throughput: ShellThroughput;
  readonly reachability: ShellReachability;
  readonly connection: ShellConnection;
  readonly sessionAction?: React.ReactNode;
  /** The desktop sidebar as its icon rail; stored in the appearance preferences by App. */
  readonly sidebarCollapsed: boolean;
  readonly onSidebarCollapsedChange: (collapsed: boolean) => void;
}

export function AppShell(props: AppShellProps): React.JSX.Element {
  const sidebarRef = useRef<HTMLElement>(null);
  const onCommandRef = useRef(props.onCommand);
  const onHelpRef = useRef(props.onHelp);
  const onNewChatRef = useRef(props.onNewChat);
  const [navOpen, setNavOpen] = useState(false);
  const [pageSlotElement, setPageSlotElement] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    onCommandRef.current = props.onCommand;
    onHelpRef.current = props.onHelp;
    onNewChatRef.current = props.onNewChat;
  }, [props.onCommand, props.onHelp, props.onNewChat]);
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent): void => {
      const target = event.target;
      const editable = target instanceof HTMLElement && (target.isContentEditable || Boolean(target.closest('[role="combobox"], [role="listbox"]')) || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName));
      // The navigation sheet and the product dialogs are native modal dialogs; match the ARIA form too.
      const inModal = target instanceof HTMLElement && Boolean(target.closest('dialog[open], [role="dialog"][aria-modal="true"]'));
      if (event.isComposing || event.altKey || editable || inModal) return;
      const command = event.metaKey || event.ctrlKey;
      if (command && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setNavOpen(false);
        onCommandRef.current();
      }
      // Browsers reserve Cmd/Ctrl+N for a new window and usually never deliver it to the
      // page; preventDefault still stops it wherever it does arrive. A held key still repeats
      // this keydown, so preventDefault runs every time but a new conversation is opened once.
      if (command && !event.shiftKey && event.key.toLowerCase() === 'n') {
        event.preventDefault();
        if (event.repeat) return;
        setNavOpen(false);
        onNewChatRef.current();
      }
      if (event.key === '?' || (event.key === '/' && event.shiftKey)) {
        event.preventDefault();
        setNavOpen(false);
        onHelpRef.current();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);
  useEffect(() => {
    if (!navOpen || typeof window.matchMedia !== 'function') return;
    // The navigation sheet exists only below the AppShell breakpoint. Widening past it unmounts the sheet
    // (its modal dialog closes and focus falls to <body>) and mounts the desktop side navigation:
    // close the state and move focus to the current route's link there.
    const compact = window.matchMedia(SHELL_COMPACT_QUERY);
    const handleChange = (): void => {
      if (compact.matches) return;
      setNavOpen(false);
      let frames = 0;
      const settle = (): void => {
        const sidebar = sidebarRef.current;
        if (!sidebar && frames++ < 120) {
          requestAnimationFrame(settle);
          return;
        }
        const active = document.activeElement;
        if (active && active !== document.body && !active.closest('dialog')) return;
        (sidebar?.querySelector<HTMLElement>('a[aria-current="page"]') ?? sidebar?.querySelector<HTMLElement>('a'))?.focus();
      };
      requestAnimationFrame(settle);
    };
    compact.addEventListener('change', handleChange);
    return () => compact.removeEventListener('change', handleChange);
  }, [navOpen]);
  const handleNavKey = (event: React.KeyboardEvent<HTMLElement>): void => {
    if (event.key !== '[' && event.key !== ']') return;
    if (event.altKey || event.metaKey || event.ctrlKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    const container = event.currentTarget;
    const index = navItems.findIndex((item) => item.id === props.route);
    const next = navItems[(index + (event.key === ']' ? 1 : -1) + navItems.length) % navItems.length];
    props.onRouteChange(next.id);
    requestAnimationFrame(() => container.querySelector<HTMLAnchorElement>(`a[href="#${next.id}"]`)?.focus());
  };
  const handleRoute = (route: RouteId): void => {
    props.onRouteChange(route);
    setNavOpen(false);
  };
  const items = navItems.map((item) => (
    <ShellNavItem key={item.id} label={t(props.locale, item.key)} icon={item.icon} href={`#${item.id}`} isSelected={props.route === item.id} testId={testId(item.key)} onSelect={() => handleRoute(item.id)} />
  ));
  const models = props.loadedModels;
  const modelsStatus: StatusBarStrings['modelsStatus'] = models === null
    ? { text: t(props.locale, 'toolbar.loaded.unknown'), testId: testId('toolbar.loaded.unknown') }
    : models.length === 0
      ? { text: t(props.locale, 'toolbar.loaded.none'), testId: testId('toolbar.loaded.none'), action: props.route === 'models' ? undefined : { label: t(props.locale, 'status.models.open'), onAction: () => handleRoute('models') } }
      : null;
  const hidden = Math.max(0, (models?.length ?? 0) - STATUS_BAR_MODEL_LIMIT);
  const statusStrings: StatusBarStrings = {
    label: t(props.locale, 'status.label'),
    modelsLabel: t(props.locale, 'toolbar.loaded.label'),
    modelsStatus,
    count: t(props.locale, 'toolbar.loaded.count', { count: String(models?.length ?? 0) }),
    countTestId: testId('toolbar.loaded.count'),
    more: t(props.locale, 'toolbar.loaded.more', { count: String(hidden) }),
    moreLabel: t(props.locale, 'toolbar.loaded.more_label', { count: String(hidden) }),
    moreTestId: testId('toolbar.loaded.more'),
  };
  const pageSlot = useMemo<PageHeaderSlot>(() => ({ element: pageSlotElement, moreLabel: t(props.locale, 'header.more') }), [pageSlotElement, props.locale]);
  // The header replaces the glass toolbar: the route's title and actions (sent here by its
  // PageHeader) between the compact menu toggle and the shell's own actions. `material-glass`
  // keeps the chrome translucent in the glass family; styles.css paints it opaque in the mlxcel family.
  const topBar = (
    <div className="app-header material-glass">
      <ShellMenuToggle label={t(props.locale, 'toolbar.menu')} testId={testId('toolbar.menu')} className="ds-icon-button mobile-menu-button" />
      <div className="app-header-page" ref={setPageSlotElement} />
      <div className="app-header-actions">
        {props.sessionAction}
        <IconButton label={t(props.locale, 'toolbar.command')} icon="command" onClick={props.onCommand} data-testid={testId('toolbar.command')} />
        <IconButton label={t(props.locale, 'toolbar.help')} icon="help" onClick={props.onHelp} data-testid={testId('toolbar.help')} />
      </div>
    </div>
  );
  const brand = <BrandMark locale={props.locale} onHome={() => handleRoute('models')} />;
  return (
    <PageHeaderSlotContext value={pageSlot}>
      <ShellFrame
        topBar={topBar}
        sideNav={<ShellSideNav ref={sidebarRef} label={t(props.locale, 'nav.primary')} header={brand} footer={<ConnectionFooter locale={props.locale} connection={props.connection} />} className="app-sidebar desktop-sidebar material-glass" onKeyDown={handleNavKey} collapse={{ isCollapsed: props.sidebarCollapsed, onCollapsedChange: props.onSidebarCollapsedChange, buttonLabel: t(props.locale, props.sidebarCollapsed ? 'nav.expand' : 'nav.collapse') }}>{items}</ShellSideNav>}
        navSheet={<ShellNavSheet label={t(props.locale, 'nav.primary')} topContent={brand} footer={<ConnectionFooter locale={props.locale} connection={props.connection} />} className="app-sidebar sheet-sidebar" testId="mobile-nav-sheet" onKeyDown={handleNavKey}>{items}</ShellNavSheet>}
        navSheetOpen={navOpen}
        onNavSheetOpenChange={setNavOpen}
      >
        {/* AppShell's main landmark is a role="main" div, so a route's <header> would map to a
            banner; an unnamed <section> scopes it back to a plain header and adds no landmark. */}
        <section className="app-content-grid">
          <PageLayout className="app-content">{props.children}</PageLayout>
        </section>
      </ShellFrame>
      <StatusBar strings={statusStrings} models={models} throughput={props.throughput} reachability={props.reachability} onOpenModel={props.onOpenModel} onMore={props.onCommand} />
    </PageHeaderSlotContext>
  );
}

// The product mark, a link home named by the application title: at the top of the side navigation
// and at the top of the compact navigation sheet. AppShell renders one or the other, never both. The
// collapsed rail shows the monogram and hides the name visually only, so the link keeps its name.
function BrandMark(props: { locale: Locale; onHome: () => void; className?: string }): React.JSX.Element {
  return <a className={props.className ?? 'brand-mark'} href="#models" title={t(props.locale, 'nav.home')} onClick={(event) => { event.preventDefault(); props.onHome(); }}><span className="brand-symbol" aria-hidden="true" /><span className="brand-name" title={t(props.locale, 'app.subtitle')} data-testid={testId('app.title')}>{t(props.locale, 'app.title')}</span></a>;
}

// AppShell renders the side navigation above its breakpoint and the navigation sheet below it, never both,
// so the one footer on the page carries the test ids.
function ConnectionFooter(props: { locale: Locale; connection: ShellConnection }): React.JSX.Element {
  return (
    <footer className="app-sidebar-footer">
      <div className="connection-status">
        <span className="connection-dot" data-state={props.connection.state} aria-hidden="true" />
        <span data-testid={testId('connection.ready')}>{props.connection.label}</span>
      </div>
      {/* Internal identifiers stay out of the summary line, collapsed until asked for. */}
      {props.connection.details ? (
        <details className="connection-details" data-testid={testId('connection.footer.details')}>
          <summary>{t(props.locale, 'connection.footer.details')}</summary>
          {props.connection.summary ? <p data-testid={testId('connection.authenticated.detail')}>{props.connection.summary}</p> : null}
          <p data-testid={testId('connection.footer.instance')}>{t(props.locale, 'connection.footer.instance', { id: props.connection.details.instance })}</p>
          <p data-testid={testId('connection.footer.sequence')}>{t(props.locale, 'connection.footer.sequence', { sequence: props.connection.details.sequence })}</p>
        </details>
      ) : null}
    </footer>
  );
}
