import React, { useEffect, useMemo, useRef, useState } from 'react';
// The first bundle imports seam modules directly, not the primitives barrel (see primitives.tsx).
import { IconButton } from './common-adapters';
import { SHELL_COMPACT_QUERY, ShellFrame, ShellMenuToggle, ShellNavItem, ShellNavSection, ShellNavSheet, ShellSideNav } from './common-app-shell';
import { PageLayout } from './common-layout';
import { Dialog } from './local-components';
import { PageHeaderSlotContext, type PageHeaderSlot } from './shell-header';
import { STATUS_BAR_MODEL_LIMIT, StatusBar, type ShellLoadedModel, type ShellReachability, type ShellThroughput, type StatusBarStrings } from './status-bar';
import type { StringKey, Locale } from '../i18n/catalog';
import type { ModelId } from '../api/types';
import { t, testId } from '../i18n/catalog';

export type { ShellLoadedModel, ShellReachability, ShellThroughput } from './status-bar';

// Fetched after sign-in: a fresh load does not show the connection details. A plain list stands in for
// a chunk that fails to arrive, as an error thrown here would unmount the whole root.
const Metadata = React.lazy(() => import('./common-metadata').then((module) => ({ default: module.Metadata }), () => ({ default: PlainMetadata })));
function PlainMetadata(props: { rows: ReadonlyArray<{ label: string; value: React.ReactNode }>; className?: string }): React.JSX.Element {
  return <div className={props.className}><dl>{props.rows.map((entry) => <div key={entry.label}><dt>{entry.label}</dt><dd>{entry.value}</dd></div>)}</dl></div>;
}

export type RouteId = 'models' | 'chat' | 'activity' | 'settings' | 'gallery';

type NavItem = { id: RouteId; key: StringKey; icon: 'models' | 'chat' | 'activity' | 'settings' | 'gallery' };

/** The routes in sidebar order, which is also the order `[` and `]` step through. */
export const navItems: NavItem[] = [
  { id: 'chat', key: 'nav.chat', icon: 'chat' },
  { id: 'models', key: 'nav.models', icon: 'models' },
  { id: 'activity', key: 'nav.activity', icon: 'activity' },
  { id: 'settings', key: 'nav.settings', icon: 'settings' },
];

/** One line of the connection details. */
export interface ShellConnectionItem {
  readonly id: string;
  readonly label: string;
  readonly value: string;
}

/** One keyboard shortcut as the help dialog lists it. `keys` are symbols, not translated. */
export interface GlobalShortcut {
  readonly id: 'command' | 'new-chat' | 'send' | 'line' | 'escape' | 'navigate' | 'help';
  readonly keys: ReadonlyArray<string>;
  readonly separator: '+' | '/';
  readonly key: StringKey;
}

/**
 * The single source for the help dialog. Cmd/Ctrl+K, Cmd/Ctrl+N and ? are handled by
 * AppShell below; Enter, Shift+Enter and Cmd/Ctrl+Enter (and Cmd/Ctrl+N again) by the chat composer; Esc by
 * Dialog and the navigation sheet; [ and ] by the sidebar. Add an entry here when a handler changes.
 */
export const globalShortcuts: ReadonlyArray<GlobalShortcut> = [
  { id: 'command', keys: ['⌘/Ctrl', 'K'], separator: '+', key: 'help.shortcut.command' },
  { id: 'new-chat', keys: ['⌘/Ctrl', 'N'], separator: '+', key: 'help.shortcut.new_chat' },
  { id: 'send', keys: ['Enter', '⌘/Ctrl Enter'], separator: '/', key: 'help.shortcut.send' },
  { id: 'line', keys: ['Shift', 'Enter'], separator: '+', key: 'help.shortcut.line' },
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
  /** Server mode, version and identifiers, opened from the status bar; null before bootstrap. */
  readonly connection: ReadonlyArray<ShellConnectionItem> | null;
  /** The conversations under New conversation, from the chat feature; `close` closes the navigation sheet. */
  readonly conversations?: (close: () => void) => React.ReactNode;
  /** Chat shows one of the conversations, so New conversation is not the current row. */
  readonly conversationOpen: boolean;
  /** A running request, a history operation or an image load: Chat would refuse a new conversation. */
  readonly conversationLocked: boolean;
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
  const [connectionOpen, setConnectionOpen] = useState(false);
  // The session can end under the open dialog; the next one must not begin with it.
  const connected = props.connection !== null;
  useEffect(() => { if (!connected) setConnectionOpen(false); }, [connected]);
  const [pageSlotElement, setPageSlotElement] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    onCommandRef.current = props.onCommand;
    onHelpRef.current = props.onHelp;
    onNewChatRef.current = props.onNewChat;
  }, [props.onCommand, props.onHelp, props.onNewChat]);
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent): void => {
      const target = event.target;
      // The navigation sheet and the product dialogs are native modal dialogs; match the ARIA form too.
      const inModal = target instanceof HTMLElement && Boolean(target.closest('dialog[open], [role="dialog"][aria-modal="true"]'));
      if (event.isComposing || event.altKey || takesText(target) || inModal) return;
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
        (sidebar?.querySelector<HTMLElement>('[aria-current]') ?? sidebar?.querySelector<HTMLElement>('a'))?.focus();
      };
      requestAnimationFrame(settle);
    };
    compact.addEventListener('change', handleChange);
    return () => compact.removeEventListener('change', handleChange);
  }, [navOpen]);
  const handleNavKey = (event: React.KeyboardEvent<HTMLElement>): void => {
    if (event.key !== '[' && event.key !== ']') return;
    // The sidebar holds the rename field, where a bracket is a character of the title.
    if (event.altKey || event.metaKey || event.ctrlKey || event.nativeEvent.isComposing || takesText(event.target)) return;
    event.preventDefault();
    const container = event.currentTarget;
    const index = navItems.findIndex((item) => item.id === props.route);
    const next = navItems[(index + (event.key === ']' ? 1 : -1) + navItems.length) % navItems.length];
    props.onRouteChange(next.id);
    requestAnimationFrame(() => (container.querySelector<HTMLElement>('[aria-current]') ?? container.querySelector<HTMLElement>(`a[href="#${next.id}"]`))?.focus());
  };
  const handleRoute = (route: RouteId): void => {
    props.onRouteChange(route);
    setNavOpen(false);
  };
  const item = (id: RouteId): React.JSX.Element | null => {
    const entry = navItems.find((candidate) => candidate.id === id);
    return entry ? <ShellNavItem key={id} label={t(props.locale, entry.key)} icon={entry.icon} href={`#${id}`} isSelected={props.route === id} testId={testId(entry.key)} onSelect={() => handleRoute(id)} /> : null;
  };
  const chatSelected = props.route === 'chat';
  // Chat's row is New conversation; the conversations sit under it. The rail has no room for
  // them, so there the row stands for the whole of Chat.
  const navigation = (rail: boolean): React.ReactNode => <>
    <ShellNavSection title={t(props.locale, 'nav.chat')}>
      <ShellNavItem label={t(props.locale, 'chat.new_conversation')} icon="compose" href="#chat" isSelected={chatSelected && (rail || !props.conversationOpen)} isDisabled={chatSelected && props.conversationLocked} testId={testId('nav.chat')} onSelect={() => { setNavOpen(false); props.onNewChat(); }} />
      {rail ? null : props.conversations?.(() => setNavOpen(false))}
    </ShellNavSection>
    <ShellNavSection title={t(props.locale, 'nav.section.server')}>{item('models')}{item('activity')}</ShellNavSection>
    <ShellNavSection title={t(props.locale, 'nav.section.app')}>{item('settings')}</ShellNavSection>
  </>;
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
  // The shell's own actions float in one pill at the top right, apart from a page's actions, which
  // sit beside its title. The slot on the left takes a page's bar only when it asks for it (Chat).
  const topBar = (
    <div className="app-header">
      <ShellMenuToggle label={t(props.locale, 'toolbar.menu')} testId={testId('toolbar.menu')} className="ds-icon-button mobile-menu-button" />
      <div className="app-header-page" ref={setPageSlotElement} />
      <div className="app-header-actions material-glass">
        <IconButton label={t(props.locale, 'toolbar.command')} icon="search" onClick={props.onCommand} data-testid={testId('toolbar.command')} />
        <IconButton label={t(props.locale, 'toolbar.help')} icon="help" onClick={props.onHelp} data-testid={testId('toolbar.help')} />
        {props.sessionAction}
      </div>
    </div>
  );
  const brand = <BrandMark locale={props.locale} onHome={() => handleRoute('models')} />;
  return (
    <PageHeaderSlotContext value={pageSlot}>
      <ShellFrame
        topBar={topBar}
        sideNav={<ShellSideNav ref={sidebarRef} label={t(props.locale, 'nav.primary')} header={brand} className="app-sidebar desktop-sidebar material-glass" onKeyDown={handleNavKey} collapse={{ isCollapsed: props.sidebarCollapsed, onCollapsedChange: props.onSidebarCollapsedChange, buttonLabel: t(props.locale, props.sidebarCollapsed ? 'nav.expand' : 'nav.collapse') }}>{navigation(props.sidebarCollapsed)}</ShellSideNav>}
        navSheet={<ShellNavSheet label={t(props.locale, 'nav.primary')} header={brand} className="app-sidebar sheet-sidebar" testId="mobile-nav-sheet" onKeyDown={handleNavKey}>{navigation(false)}</ShellNavSheet>}
        navSheetOpen={navOpen}
        onNavSheetOpenChange={setNavOpen}
      >
        {/* AppShell's main landmark is a role="main" div, so a route's <header> would map to a
            banner; an unnamed <section> scopes it back to a plain header and adds no landmark. */}
        <section className="app-content-grid">
          <PageLayout className="app-content">{props.children}</PageLayout>
        </section>
      </ShellFrame>
      <StatusBar strings={statusStrings} models={models} throughput={props.throughput} reachability={props.reachability} onOpenModel={props.onOpenModel} onMore={props.onCommand} onConnection={props.connection ? () => setConnectionOpen(true) : undefined} />
      <Dialog open={connectionOpen && connected} title={t(props.locale, 'connection.footer.details')} onClose={() => setConnectionOpen(false)} testId="connection-dialog" closeLabel={t(props.locale, 'common.close')} size="small">
        <React.Suspense fallback={null}><Metadata className="connection-details" rows={(props.connection ?? []).map((entry) => ({ label: entry.label, value: <span data-testid={`connection-${entry.id}`}>{entry.value}</span> }))} /></React.Suspense>
      </Dialog>
    </PageHeaderSlotContext>
  );
}

/** Where a printable key belongs to the control and is never a shortcut. */
function takesText(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || target.closest('[role="combobox"], [role="listbox"]') !== null || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName));
}

// The product mark, a link home named by the application title: at the top of the side navigation
// and at the top of the compact navigation sheet. AppShell renders one or the other, never both. The
// collapsed rail shows the monogram and hides the name visually only, so the link keeps its name.
function BrandMark(props: { locale: Locale; onHome: () => void; className?: string }): React.JSX.Element {
  return <a className={props.className ?? 'brand-mark'} href="#models" title={t(props.locale, 'nav.home')} onClick={(event) => { event.preventDefault(); props.onHome(); }}><span className="brand-symbol" aria-hidden="true" /><span className="brand-name" title={t(props.locale, 'app.subtitle')} data-testid={testId('app.title')}>{t(props.locale, 'app.title')}</span></a>;
}
