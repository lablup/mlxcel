// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { useEffect, useRef } from 'react';
import type { ModelLifecycleState, WebUiSnapshot } from './api/types';
import { clearNotices, dismissNotice, notify } from './design-system/notices';
import type { Locale } from './i18n/catalog';
import { t } from './i18n/catalog';

const noticeKey = (id: string): string => `model-start:${id}`;

/**
 * A model that is starting is one notification entry, updated in place under its key, beside
 * its status-bar item: "Preparing" while the server loads it, then that it is running (closing
 * itself) or that it did not start (kept until dismissed, with the way to Models). Nothing is
 * posted for a model that was already running when the catalog was first read, and signing out
 * clears the entries, since they describe a server the shell no longer reads.
 */
export function useModelStartNotices(locale: Locale, snapshot: WebUiSnapshot, openModels: () => void): void {
  const seen = useRef(new Map<string, ModelLifecycleState>());
  const posted = useRef(new Map<string, string>());
  const openModelsRef = useRef(openModels);
  useEffect(() => { openModelsRef.current = openModels; });
  const known = snapshot.auth.status === 'authenticated' && snapshot.catalogSequence !== null;
  useEffect(() => {
    if (!known) {
      if (seen.current.size > 0) clearNotices();
      seen.current = new Map();
      posted.current = new Map();
      return;
    }
    const next = new Map<string, ModelLifecycleState>();
    for (const entry of snapshot.catalog) {
      const id = entry.identity.id;
      const state = entry.lifecycle.state;
      const previous = seen.current.get(id);
      next.set(id, state);
      const model = entry.identity.display_name;
      if (state !== 'loading') posted.current.delete(id);
      if (state === 'loading') {
        // The catalog updates while a model loads; the same notice is posted once, not on every update.
        const title = t(locale, 'notice.model.preparing', { model });
        if (posted.current.get(id) !== title) {
          posted.current.set(id, title);
          notify({ key: noticeKey(id), title, progress: 'indeterminate' });
        }
      } else if (previous === 'loading') {
        if (state === 'ready') notify({ key: noticeKey(id), title: t(locale, 'notice.model.running', { model }), tone: 'success', duration: 6 });
        else if (state === 'failed') notify({ key: noticeKey(id), title: t(locale, 'notice.model.failed', { model }), tone: 'error', action: { label: t(locale, 'status.models.open'), onAction: () => openModelsRef.current() } });
        else dismissNotice(noticeKey(id));
      }
    }
    for (const [id, state] of seen.current) if (state === 'loading' && !next.has(id)) { dismissNotice(noticeKey(id)); posted.current.delete(id); }
    seen.current = next;
  }, [known, snapshot.catalog, locale]);
}
