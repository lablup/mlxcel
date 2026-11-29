// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';

/**
 * A list row that activates as a whole: a native `type="button"` that keeps its element, class
 * and ref, with no pill, fill or minimum size of its own. The row's own stylesheet lays it out
 * (Chat's conversation rows, the Settings drill rows and search results). Use Button or
 * IconButton for an action; this is for a row whose whole box is the target.
 */
export function RowButton(props: Omit<React.ComponentPropsWithRef<'button'>, 'type'>): React.JSX.Element {
  return <button {...props} type="button" />;
}
