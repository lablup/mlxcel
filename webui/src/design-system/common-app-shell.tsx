// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { AppShell as CommonAppShell } from '@lablup/ui-common/AppShell';
import { SideNav, SideNavCollapseButton, SideNavItem, SideNavRenderContext, SideNavSection } from '@lablup/ui-common/SideNav';
import { MobileNavToggle } from '@lablup/ui-common/MobileNav';
import { glyph, Icon, type IconName } from './icons';

/**
 * Below this width the side navigation moves into the navigation sheet: ui-common AppShell's `lg`
 * breakpoint (1024 px under the neutral theme), which switches to the wide layout at equality.
 */
export const SHELL_COMPACT_QUERY = '(width < 1024px)';

export interface ShellFrameProps {
  /** The application bar, rendered in AppShell's banner landmark at every width. */
  readonly topBar: React.ReactNode;
  /** The desktop side navigation (`ShellSideNav`); AppShell renders it only above the breakpoint. */
  readonly sideNav: React.ReactNode;
  /** The compact navigation sheet (`ShellNavSheet`); AppShell renders it only below the breakpoint. */
  readonly navSheet: React.ReactNode;
  readonly navSheetOpen: boolean;
  readonly onNavSheetOpenChange: (open: boolean) => void;
  readonly children: React.ReactNode;
}

/**
 * ui-common AppShell: the skip link, the banner and main landmarks, the inline side navigation
 * and the compact navigation sheet. The shell fills the viewport (`height="fill"`): the main landmark is the
 * one region that scrolls, so content never passes under the bar, the side navigation or the
 * status bar, and AppShell makes main a keyboard stop while it overflows. The product stylesheets
 * paint the chrome (`variant="section"` keeps AppShell's own backgrounds neutral). The sheet is
 * controlled so the shell can close it from its shortcuts.
 */
export function ShellFrame(props: ShellFrameProps): React.JSX.Element {
  return (
    <CommonAppShell
      className="app-shell"
      height="fill"
      variant="section"
      contentPadding={0}
      topNav={props.topBar}
      sideNav={props.sideNav}
      mobileNav={{ breakpoint: 'lg', hasToggle: false, isOpen: props.navSheetOpen, onOpenChange: props.onNavSheetOpenChange, content: props.navSheet }}
    >
      {props.children}
    </CommonAppShell>
  );
}

/** The desktop rail: 240 px, or the 64 px icon rail while `isCollapsed`. Controlled, so the shell can store it. */
export interface ShellNavCollapse {
  readonly isCollapsed: boolean;
  readonly onCollapsedChange: (isCollapsed: boolean) => void;
  /** The localized name of the collapse button. */
  readonly buttonLabel: string;
}

type NavContainerProps = {
  readonly label: string;
  readonly header?: React.ReactNode;
  readonly className?: string;
  readonly onKeyDown?: (event: React.KeyboardEvent<HTMLElement>) => void;
  readonly children: React.ReactNode;
};

/**
 * ui-common SideNav as the desktop navigation landmark, named by `label`. `collapse` is SideNav's
 * own `collapsible` option in its controlled form: SideNav renders the icon-only rail (each item
 * named by its label, with a tooltip), its toggle sits in the header row beside the product mark,
 * and `data-collapsed` lets the product stylesheet size the rail.
 */
export const ShellSideNav = React.forwardRef<HTMLElement, NavContainerProps & { readonly collapse?: ShellNavCollapse }>((props, ref) => (
  <SideNav ref={ref} aria-label={props.label} header={<div className="app-sidebar-head">{props.header}{props.collapse ? <SideNavCollapseButton label={props.collapse.buttonLabel} className="app-sidebar-toggle"><Icon name="sidebar" /></SideNavCollapseButton> : null}</div>} className={props.className} onKeyDown={props.onKeyDown} collapsible={props.collapse ? { ...props.collapse, hasButton: false } : false} data-collapsed={props.collapse?.isCollapsed ? 'true' : 'false'}>
    {props.children}
  </SideNav>
));
ShellSideNav.displayName = 'ShellSideNav';

/**
 * The same SideNav as the compact navigation sheet (SideNav's `drawer` rendering): a ui-common MobileNav (a native modal dialog that
 * traps focus, closes on Escape and returns focus to its opener) named by `label`. `header`, the
 * product mark, stands beside Close. SideNav hands props it does not know to the MobileNav, whose
 * `label` names the dialog and its landmark when the header is not text.
 */
export function ShellNavSheet(props: NavContainerProps & { readonly testId?: string }): React.JSX.Element {
  const name = { label: props.label };
  return (
    <SideNavRenderContext value="drawer">
      <SideNav {...name} header={props.header} className={props.className} onKeyDown={props.onKeyDown} data-testid={props.testId}>
        {props.children}
      </SideNav>
    </SideNavRenderContext>
  );
}

export interface ShellNavItemProps {
  readonly label: string;
  readonly icon: IconName;
  readonly href: string;
  readonly isSelected: boolean;
  readonly isDisabled?: boolean;
  readonly onSelect: () => void;
  readonly testId?: string;
}

/** A ui-common SideNavSection: a named group of items under a small label, hidden visually in the rail. */
export function ShellNavSection(props: { readonly title: string; readonly children: React.ReactNode }): React.JSX.Element {
  return <SideNavSection title={props.title}>{props.children}</SideNavSection>;
}

/** A ui-common SideNavItem link; a plain activation stays in the app (no hash navigation of its own). */
export function ShellNavItem(props: ShellNavItemProps): React.JSX.Element {
  return (
    <SideNavItem
      label={props.label}
      icon={glyph(props.icon)}
      href={props.href}
      isSelected={props.isSelected}
      isDisabled={props.isDisabled}
      data-testid={props.testId}
      onClick={(event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        props.onSelect();
      }}
    />
  );
}

/** ui-common MobileNavToggle: renders only below the breakpoint and opens the navigation sheet. */
export function ShellMenuToggle(props: { readonly label: string; readonly testId?: string; readonly className?: string }): React.JSX.Element {
  return <MobileNavToggle label={props.label} data-testid={props.testId} className={props.className}><Icon name="menu" /></MobileNavToggle>;
}
