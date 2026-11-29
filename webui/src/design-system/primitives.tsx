// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The design system's one public surface for feature pages: every adapter over ui-common and
// the product's own controls. Feature pages import from here, never from the package.
//
// The first-paint modules (app.tsx, design-system/shell.tsx, provider-surfaces.tsx,
// command-palette.tsx) import the individual seam modules instead: the bundler keeps whatever a
// barrel re-exports in the chunk that imports the barrel, so importing it from the entry would
// pull every screen's controls (Table, Selector, TabList) into the first bundle.
export { Button, IconButton, StatusBadge, ProgressBar, EmptyState, useButtonFeedback } from './common-adapters';
export type { ButtonFeedback, ButtonProps, ButtonTone, LifecycleState } from './common-adapters';
export { ACTION_VERBS, ActionButton, actionVerb } from './action-button';
export type { ActionVerb } from './action-button';
export { Tabs, useTabStrip } from './common-tabs';
export { DataTable, ROW_PRIMARY_CLASS, useOverflowRegion } from './common-table';
export type { DataTableColumn, SortDirection } from './common-table';
export { Select } from './common-select';
// Kept for the screens that have not moved to sized dialogs yet (#3521 to #3524); #3525 removes it.
export { Drawer } from './common-drawer';
export { Tooltip } from './common-overlays';
export { ActionMenu } from './common-menu';
export type { ActionMenuProps, MenuAction } from './common-menu';
export { ErrorBanner, LoadingStatus, NoticeBanner } from './common-feedback';
export { notify, dismissNotice } from './notices';
export type { Notice, NoticeTone } from './notices';
export { Card, PageHeader, PageLayout, SmoothHeight } from './common-layout';
export { Icon } from './icons';
export type { IconName } from './icons';
export { Badge, CountBadge, StatCard, StatCardRow, StatSummary, Timestamp } from './common-data';
export { Field, Dialog, ConfirmDialog, useConfirm, Inspector, StaticTable, DenseList, AuthGate, LoginView, SchemaMismatchView, Toggle } from './local-components';
export type { ConfirmDialogProps, ConfirmRequest, DialogProps, DialogSize, DialogTabs } from './local-components';
export { OverflowMenu } from './common-menu';
export type { OverflowMenuItem } from './common-menu';
