// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The Models screen's inline error banner: a plain title and recovery line, the recovery action,
// and the raw server reason kept inside a closed Details disclosure (#1910), so an internal id
// or a server message is never user copy until the user asks for it.
import React from 'react';
import { Button, Disclosure, ErrorBanner } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';

export function ModelsErrorBanner(props: {
  locale: Locale;
  title: string;
  body: string;
  /** The raw reason (a server message, an exception text); omitted when there is none. */
  detail?: string | null;
  testId: string;
  onRetry?: () => void;
}): React.JSX.Element {
  const action =
    props.detail || props.onRetry ? (
      <div className="models-error-actions">
        {props.detail ? (
          <Disclosure className="models-error-details" label={t(props.locale, 'models.library.disclosure')}>
            <p className="models-wrap">{props.detail}</p>
          </Disclosure>
        ) : null}
        {props.onRetry ? <Button onClick={props.onRetry}>{t(props.locale, 'models.library.refresh')}</Button> : null}
      </div>
    ) : undefined;
  return <ErrorBanner title={props.title} body={props.body} testId={props.testId} action={action} />;
}
