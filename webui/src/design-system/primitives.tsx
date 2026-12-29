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
export { Tooltip } from './common-overlays';
export { ActionMenu } from './common-menu';
export type { ActionMenuProps, MenuAction } from './common-menu';
export { ErrorBanner, LoadingStatus, NoticeBanner } from './common-feedback';
export { notify, dismissNotice } from './notices';
export type { Notice, NoticeTone } from './notices';
export { Card, PageHeader, PageLayout, SmoothHeight } from './common-layout';
export { Disclosure, Link, List, ListRow } from './common-content';
export type { ListRowProps } from './common-content';
export { Metadata } from './common-metadata';
export type { MetadataRow } from './common-metadata';
export { Field } from './common-input';
export type { FieldProps } from './common-input';
export { FileField, FilterChips, SliderField, TextAreaField, Toggle } from './common-form';
export type { FilterChip, FilterChipsProps } from './common-form';
export { Icon } from './icons';
export type { IconName } from './icons';
export { Badge, CountBadge, StatCard, StatCardRow, StatSummary, Timestamp } from './common-data';
export { Dialog, ConfirmDialog, useConfirm, AuthGate, LoginView, SchemaMismatchView } from './local-components';
export type { ConfirmDialogProps, ConfirmRequest, DialogProps, DialogSize, DialogTabs } from './local-components';
export { Markdown, type MarkdownComponents } from './common-markdown';
