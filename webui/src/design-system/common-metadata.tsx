// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Label and value pairs over ui-common MetadataList. Small enough for the first bundle (the
// connection details). The list uses its stacked form, whose row is one element holding the term
// and the value, so a row keeps its own id, class and data attributes and each screen lays it out.
import React from 'react';
import { MetadataList, MetadataListItem } from '@lablup/ui-common/MetadataList';

export interface MetadataRow {
  readonly label: string;
  readonly value: React.ReactNode;
  /** Attributes of the row element (id, data-setting). */
  readonly row?: Readonly<Record<string, string | undefined>>;
}

export function Metadata(props: { rows: ReadonlyArray<MetadataRow>; className?: string; testId?: string }): React.JSX.Element {
  return (
    <MetadataList className={`ds-metadata ${props.className ?? ''}`.trim()} data-testid={props.testId} label={{ position: 'top' }}>
      {props.rows.map((entry) => <MetadataListItem {...entry.row} key={entry.label} label={entry.label}>{entry.value}</MetadataListItem>)}
    </MetadataList>
  );
}
