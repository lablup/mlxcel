// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// An action menu behind an icon-only trigger: ui-common's DropdownMenu, anchored to the trigger
// through CSS anchor positioning in a popover layer (the top layer, so a table's scrolling
// overflow region does not clip it, and nothing is inserted into a <style>). The trigger is the
// same outlined icon button as IconButton, with its accessible name and tooltip. Menus are for a
// short list of immediate actions; one horizontal ellipsis (`more`) is every overflow menu
// (docs/webui/design-system.md#icons). Chat's message and composer menus and a Models row's
// overflow menu (the actions a row holds besides its one primary pill) are this one component.
import React from 'react';
import { Button as CommonButton } from '@lablup/ui-common/Button';
import { DropdownMenu, DropdownMenuItem } from '@lablup/ui-common/DropdownMenu';
import { Icon, type IconName } from './icons';

export interface MenuAction {
  /** Stable identity of the row; it keeps focus on the row while the list around it changes. */
  readonly id: string;
  readonly label: string;
  readonly onSelect: () => void;
  readonly disabled?: boolean;
  readonly icon?: IconName;
  /** Drawn in the error color: Delete and the other destructive verbs. */
  readonly destructive?: boolean;
  readonly testId?: string;
}

export interface ActionMenuProps {
  /** The trigger's accessible name and tooltip ("More response actions"); the menu is named by it. */
  readonly label: string;
  readonly actions: ReadonlyArray<MenuAction>;
  /** The trigger glyph; `more` (the horizontal ellipsis) unless the menu adds something. */
  readonly icon?: IconName;
  readonly placement?: 'above' | 'below';
  readonly disabled?: boolean;
  readonly className?: string;
  readonly testId?: string;
}

/** A menu with no actions renders nothing, so a row never shows an ellipsis that opens empty. */
export function ActionMenu({ label, actions, icon = 'more', placement = 'below', disabled = false, className = '', testId }: ActionMenuProps): React.JSX.Element | null {
  if (actions.length === 0) return null;
  return (
    <DropdownMenu
      presentation="popover"
      placement={placement}
      alignment="end"
      hasChevron={false}
      menuWidth="max-content"
      renderTrigger={(trigger) => (
        // Astryx's button props leave out `title`; the native tooltip carries the name, as IconButton's does.
        <CommonButton {...trigger} {...({ title: label } as object)} isIconOnly icon={<Icon name={icon} />} label={label} variant="secondary" isDisabled={disabled} data-testid={testId} className={`ds-icon-button ${className}`.trim()} />
      )}
    >
      {actions.map((action) => (
        <DropdownMenuItem
          key={action.id}
          label={action.label}
          icon={action.icon ? <Icon name={action.icon} /> : undefined}
          isDisabled={action.disabled}
          variant={action.destructive ? 'destructive' : 'default'}
          onClick={() => action.onSelect()}
          // The row's test id: DropdownMenuItem forwards its ref to the role="menuitem" root but
          // takes no data attributes.
          ref={(element: HTMLElement | null) => {
            if (element && action.testId) element.dataset.testid = action.testId;
          }}
        />
      ))}
    </DropdownMenu>
  );
}
