// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// A row's overflow menu over ui-common DropdownMenu: the actions a list row holds besides its one
// primary pill, behind a horizontal ellipsis. The menu is anchored to its trigger in the top
// layer, so a table's scrolling overflow region does not clip it, and it positions itself
// through the Astryx layer rules the CSP allowlist already covers.
import React from 'react';
import { Button as CommonButton } from '@lablup/ui-common/Button';
import { DropdownMenu, DropdownMenuItem } from '@lablup/ui-common/DropdownMenu';
import { Icon } from './icons';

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
