// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The fixed table of destructive and stop actions (docs/webui/design-system.md#buttons): one
// word per action in each language, a square for Stop and a trash can for Delete. A screen names
// such an action through this table, never with its own string, so the verbs cannot drift.
import React from 'react';
import { Button, type ButtonProps, type ButtonTone } from './common-adapters';
import type { IconName } from './icons';
import type { Locale, StringKey } from '../i18n/catalog';
import { t } from '../i18n/catalog';

export type ActionVerb = 'stop' | 'delete' | 'remove' | 'disconnect' | 'cancel';

export const ACTION_VERBS: Readonly<Record<ActionVerb, { readonly key: StringKey; readonly icon?: IconName; readonly tone: ButtonTone }>> = {
  stop: { key: 'common.stop', icon: 'stop', tone: 'secondary' },
  delete: { key: 'common.delete', icon: 'trash', tone: 'danger' },
  remove: { key: 'common.remove', tone: 'danger' },
  disconnect: { key: 'common.disconnect', tone: 'danger' },
  cancel: { key: 'common.cancel', tone: 'secondary' },
};

/** The table's word for an action, for a confirmation's confirm label or a menu row. */
export function actionVerb(locale: Locale, verb: ActionVerb): string {
  return t(locale, ACTION_VERBS[verb].key);
}

/**
 * A button for one of the table's actions: its word, its icon and its tone. Pass `aria-label`
 * when a row holds several (the visible word stays the table's; the name adds the object).
 * Destructive ones confirm first, through `useConfirm`.
 */
export function ActionButton({ verb, locale, tone, ...rest }: Omit<ButtonProps, 'children' | 'icon' | 'tone'> & { verb: ActionVerb; locale: Locale; tone?: ButtonTone }): React.JSX.Element {
  const entry = ACTION_VERBS[verb];
  return <Button {...rest} tone={tone ?? entry.tone} icon={entry.icon}>{actionVerb(locale, verb)}</Button>;
}
