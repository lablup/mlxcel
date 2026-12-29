// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { Disclosure as SharedDisclosure } from '../../design-system/primitives';

// Activity re-renders on every 2 s runtime poll, so a closed disclosure must cost nothing:
// `children` is a render function that is not called until the reader opens it.
export function Disclosure(props: { summary: React.ReactNode; className?: string; testId?: string; children: () => React.ReactNode }): React.JSX.Element {
  return <SharedDisclosure label={props.summary} className={props.className} testId={props.testId}>{props.children}</SharedDisclosure>;
}
