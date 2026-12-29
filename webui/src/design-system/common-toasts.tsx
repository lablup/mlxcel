// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { NotificationStack, type NotificationStackItem } from '@lablup/ui-common/components/NotificationStack';
import { dismissNotice, useNotices, type Notice } from './notices';

/** Toasts shown at once; older ones wait their turn (docs/webui/design-system.md#notices). */
export const TOAST_LIMIT = 3;

function toItem(notice: Notice): NotificationStackItem {
  return {
    key: notice.key,
    title: notice.title,
    description: notice.body,
    status: notice.tone ?? 'info',
    percent: typeof notice.progress === 'number' ? Math.max(0, Math.min(100, notice.progress)) : undefined,
    isProgressIndeterminate: notice.progress === 'indeterminate',
    progressLabel: notice.title,
    duration: notice.duration ?? null,
    actionText: notice.action?.label,
    onAction: notice.action?.onAction,
  };
}

/**
 * The bottom-right toast stack over ui-common NotificationStack: 360 px wide, at most three
 * visible, above the status bar (adapter CSS). Mounted once by App while a notice exists, and fetched
 * as its own chunk after the first paint, so it costs the first bundle nothing.
 */
export function ToastStack(): React.JSX.Element {
  const notices = useNotices();
  return <NotificationStack className="ds-toast-stack" data-testid="toast-stack" notifications={notices.map(toItem)} maxVisible={TOAST_LIMIT} onClose={(key) => dismissNotice(String(key))} />;
}
