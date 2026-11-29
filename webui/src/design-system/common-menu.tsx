// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// An action menu behind an icon-only trigger: ui-common's DropdownMenu, anchored to the trigger
// through CSS anchor positioning (a popover layer, so nothing is inserted into a <style>). The
// trigger is the same outlined icon button as IconButton, with its accessible name and tooltip.
// Menus are for a short list of immediate actions; one horizontal ellipsis (`more`) is every
// overflow menu (docs/webui/design-system.md#icons).
import React from 'react';
import { DropdownMenu } from '@lablup/ui-common/DropdownMenu';
import { Icon, type IconName } from './icons';

export interface MenuAction {
  /** Stable row identity. */
  readonly id: string;
  readonly label: string;
  readonly onSelect: () => void;
  readonly disabled?: boolean;
  readonly icon?: IconName;
}

export interface ActionMenuProps {
  /** The trigger's accessible name and tooltip ("More response actions"). */
  readonly label: string;
  readonly actions: ReadonlyArray<MenuAction>;
  /** The trigger glyph; `more` (the horizontal ellipsis) unless the menu adds something. */
  readonly icon?: IconName;
  readonly placement?: 'above' | 'below';
  readonly disabled?: boolean;
  readonly className?: string;
  readonly testId?: string;
}

export function ActionMenu({ label, actions, icon = 'more', placement = 'below', disabled = false, className = '', testId }: ActionMenuProps): React.JSX.Element {
  // Astryx's Button props leave out the native `title`; the product keeps it as the tooltip, as IconButton does.
  const button = { label, icon: <Icon name={icon} />, isIconOnly: true, variant: 'secondary' as const, isDisabled: disabled, className: `ds-icon-button ds-action-menu-trigger ${className}`.trim(), title: label, 'data-testid': testId };
  return <DropdownMenu presentation="popover" placement={placement} alignment="end" hasChevron={false} menuWidth="max-content" button={button} items={actions.map((action) => ({ id: action.id, label: action.label, onClick: action.onSelect, isDisabled: action.disabled, icon: action.icon ? <Icon name={action.icon} /> : undefined }))} />;
}
