// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest';
import type { SettingsResponse } from '../../api/settings';
import { t } from '../../i18n/catalog';
import { schemaIndex, searchSettings, STATIC_INDEX } from './settings-index';

const anchors = (query: string, entries = STATIC_INDEX): string[] => searchSettings(query, entries).map((entry) => `${entry.section}:${entry.anchor}`);

describe('Settings search index', () => {
  it('labels every static row in both locales, with one entry per anchor and section', () => {
    const keys = STATIC_INDEX.map((entry) => `${entry.section}:${entry.anchor}`);
    expect(new Set(keys).size).toBe(keys.length);
    for (const entry of STATIC_INDEX) {
      expect(entry.label.en.trim(), entry.anchor).not.toBe('');
      expect(entry.label.ko.trim(), entry.anchor).not.toBe('');
    }
  });

  it('finds a row by its English label, its Korean label or its internal name, whatever the UI locale', () => {
    expect(anchors('contrast')).toEqual(['appearance:appearance.high_contrast']);
    expect(anchors(t('ko', 'settings.high_contrast'))).toEqual(['appearance:appearance.high_contrast']);
    expect(anchors('top_k')).toEqual(['requests:requests.top_k']);
    // Case, width and surrounding space do not matter; every word must match.
    expect(anchors('  REDUCE   motion ')).toEqual(['appearance:appearance.reduce_motion']);
    expect(anchors('reduce zzz')).toEqual([]);
    expect(anchors('   ')).toEqual([]);
  });

  it('lists label matches before description matches, and finds rows one drill-down level in', () => {
    const glass = searchSettings(t('en', 'settings.glass_intensity'), STATIC_INDEX);
    expect(glass[0]).toMatchObject({ section: 'appearance', anchor: 'appearance.glass_intensity', level: 'appearance.glass' });
    expect(searchSettings('seed', STATIC_INDEX)[0]).toMatchObject({ section: 'requests', anchor: 'requests.seed', level: 'requests.advanced' });
  });

  it('adds live and startup rows from the last-read schema, by catalog label or raw name', () => {
    const response: SettingsResponse = {
      schema: [
        { name: 'default_temperature', type: 'float', default: 0.8, mutable: true, allowed: null, help: 'Temperature' },
        { name: 'default_dry_base', type: 'float', default: 1.75, mutable: true, allowed: null, help: 'DRY base' },
        { name: 'brand_new_knob', type: 'int', default: 1, mutable: true, allowed: null, help: 'A knob newer than this UI' },
        { name: 'n_parallel', type: 'int', default: 1, mutable: false, allowed: null, help: 'Slots', reason: 'restart required' },
        { name: 'unlabelled_field', type: 'int', default: 1, mutable: false, allowed: null, help: 'Startup', reason: 'restart required' },
      ],
      current: {},
      fingerprint: 'a'.repeat(64),
    };
    const entries = [...STATIC_INDEX, ...schemaIndex(response)];
    expect(searchSettings(t('ko', 'settings.live.default_dry_base'), entries)[0]).toMatchObject({ section: 'model', anchor: 'live.default_dry_base', level: 'model.live.dry', needsModel: true });
    expect(searchSettings('brand_new_knob', entries)[0]).toMatchObject({ section: 'model', anchor: 'live.brand_new_knob', level: 'model.live.other' });
    expect(searchSettings(t('en', 'settings.startup.n_parallel'), entries).map((entry) => entry.anchor)).toContain('startup.n_parallel');
    expect(searchSettings('unlabelled_field', entries)[0]).toMatchObject({ section: 'server', anchor: 'server.other', level: 'server.details' });
    // The drill rows of the levels the schema fills are searchable too.
    expect(entries.some((entry) => entry.anchor === 'drill.model.live.dry')).toBe(true);
    expect(entries.some((entry) => entry.anchor === 'drill.model.live.diffusion')).toBe(false);
    expect(schemaIndex(null)).toEqual([]);
  });
});
