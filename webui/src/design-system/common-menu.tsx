// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// An action menu behind an icon-only trigger: ui-common's DropdownMenu, anchored to the trigger
// through CSS anchor positioning (a popover layer, so nothing is inserted into a <style>). The
// trigger is the same outlined icon button as IconButton, with its accessible name and tooltip.
// Menus are for a short list of immediate actions; one horizontal ellipsis (`more`) is every
// overflow menu (docs/webui/design-system.md#icons).
//
// OverflowMenu is the list-row variant: the actions a row holds besides its one primary pill,
// with per-item test ids and a destructive tone, rendered in the top layer so a table's
// scrolling overflow region does not clip it.
import React from 'react';
import { Button as CommonButton } from '@lablup/ui-common/Button';
import { DropdownMenu, DropdownMenuItem } from '@lablup/ui-common/DropdownMenu';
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

export type OverflowMenuItem = {
  /** Stable identity of the row; it keeps focus on the row while the list around it changes. */
  readonly id: string;
  readonly label: string;
  readonly onSelect: () => void;
  readonly disabled?: boolean;
  /** Drawn in the error color: Delete and the other destructive verbs. */
  readonly destructive?: boolean;
  readonly testId?: string;
};

/**
 * The trigger is an icon button named by `label` ("More actions for alpha"); the menu is named
 * by it. A menu with no items renders nothing, so a row never shows an ellipsis that opens empty.
 */
export function OverflowMenu(props: { label: string; items: readonly OverflowMenuItem[]; testId?: string; className?: string }): React.JSX.Element | null {
  if (props.items.length === 0) return null;
  return (
    <DropdownMenu
      presentation="popover"
      placement="below"
      alignment="end"
      hasChevron={false}
      menuWidth="max-content"
      renderTrigger={(trigger) => (
        // Astryx's button props leave out `title`; the native tooltip carries the name, as IconButton's does.
        <CommonButton {...trigger} {...({ title: props.label } as object)} isIconOnly icon={<Icon name="more" />} label={props.label} variant="secondary" data-testid={props.testId} className={`ds-icon-button ${props.className ?? ''}`.trim()} />
      )}
    >
      {props.items.map((item) => (
        <DropdownMenuItem
          key={item.id}
          label={item.label}
          isDisabled={item.disabled}
          variant={item.destructive ? 'destructive' : 'default'}
          onClick={() => item.onSelect()}
          // The row's test id: DropdownMenuItem forwards its ref to the role="menuitem" root but
          // takes no data attributes.
          ref={(element: HTMLElement | null) => {
            if (element && item.testId) element.dataset.testid = item.testId;
          }}
        />
      ))}
    </DropdownMenu>
  );
}
