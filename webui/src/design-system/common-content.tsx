// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Lists, disclosures and links over ui-common. Kept out of the first bundle.
import React from 'react';
import { Collapsible } from '@lablup/ui-common/Collapsible';
import { List as CommonList, ListItem } from '@lablup/ui-common/List';

export { Link } from '@lablup/ui-common/Link';

export function List(props: { children: React.ReactNode; label?: string; className?: string; testId?: string; onKeyDown?: (event: React.KeyboardEvent<HTMLElement>) => void }): React.JSX.Element {
  return <CommonList aria-label={props.label} className={props.className} data-testid={props.testId} onKeyDown={props.onKeyDown}>{props.children}</CommonList>;
}

export interface ListRowProps {
  readonly label: React.ReactNode;
  readonly description?: React.ReactNode;
  /** A control or glyph at the inline end; a press on a control there does not activate the row. */
  readonly end?: React.ReactNode;
  /** The row stands for where the person is (aria-current="page" on its button). */
  readonly current?: boolean;
  readonly disabled?: boolean;
  readonly onClick?: () => void;
  readonly className?: string;
  readonly title?: string;
  /** Written as data-anchor on the row. */
  readonly anchor?: string;
  readonly testId?: string;
  /** The row element; the row's own button is its first button. */
  readonly ref?: React.Ref<HTMLLIElement>;
}

/** A list row that activates as a whole through its own button. */
export function ListRow(props: ListRowProps): React.JSX.Element {
  // ListItem passes its rest props to the row, and moves aria-current to the button itself.
  const rest = { 'data-testid': props.testId, 'data-anchor': props.anchor, 'data-current': props.current || undefined, title: props.title, ...(props.current ? { 'aria-current': 'page' as const } : {}) };
  return <ListItem {...rest} ref={props.ref} className={props.className} label={props.label} description={props.description} endContent={props.end} isSelected={props.current} isDisabled={props.disabled} onClick={props.onClick} />;
}

/** A section that opens and closes under its own button. Pass `lazy` to build the content only while open. */
export function Disclosure(props: { label: React.ReactNode; children: React.ReactNode | (() => React.ReactNode); open?: boolean; onOpenChange?: (open: boolean) => void; className?: string; testId?: string }): React.JSX.Element {
  const [ownOpen, setOwnOpen] = React.useState(false);
  const open = props.open ?? ownOpen;
  const change = (next: boolean): void => { setOwnOpen(next); props.onOpenChange?.(next); };
  return (
    <Collapsible className={`ds-disclosure ${props.className ?? ''}`.trim()} data-testid={props.testId} trigger={props.label} chevronPosition="start" isOpen={open} onOpenChange={change}>
      {typeof props.children === 'function' ? (open ? props.children() : null) : props.children}
    </Collapsible>
  );
}
