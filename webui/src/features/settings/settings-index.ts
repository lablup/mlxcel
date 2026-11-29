// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The Settings search index. Static rows (Appearance, Requests, the model selector, the next-run
// profile, the observed context) are listed here and the tabs render from these same lists, so a
// row cannot exist without its index entry. Live and startup rows come from the selected model's
// last-read /settings schema, because the server decides which of them exist. Matching runs
// client-side over each row's catalog strings in English and Korean together, plus its raw key.
import type { SettingSpec, SettingsResponse } from '../../api/settings';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import { GENERATION_FIELDS, type GenerationField } from './generation-defaults';
import { liveSettingGroup, type LiveSettingGroup } from './live-settings-groups';
import { drillAnchor, type SettingsLevel } from './settings-layout';
import { settingHelp, settingLabel, startupLabel } from './setting-control';
import { SETTINGS_SECTIONS, type SettingsSection } from './sections';
import { hasUnknownSpelling } from './value-text';

const LOCALES: readonly Locale[] = ['en', 'ko'];

/** A static row: its anchor, where it lives, and the catalog keys it is labelled and described by. */
export interface StaticRow {
  readonly anchor: string;
  readonly label: StringKey;
  readonly description?: StringKey;
  /** The internal name, searchable as typed. */
  readonly raw?: string;
}

export const APPEARANCE_ROWS: readonly StaticRow[] = [
  { anchor: 'appearance.locale', label: 'settings.locale' },
  { anchor: 'appearance.theme', label: 'settings.theme' },
  { anchor: 'appearance.color_scheme', label: 'settings.color_scheme' },
  { anchor: 'appearance.high_contrast', label: 'settings.high_contrast' },
  { anchor: 'appearance.reduce_motion', label: 'settings.reduce_motion' },
  { anchor: 'appearance.reduce_transparency', label: 'settings.reduce_transparency' },
];
export const APPEARANCE_GLASS_ROWS: readonly StaticRow[] = [
  { anchor: 'appearance.material', label: 'settings.material' },
  { anchor: 'appearance.glass_intensity', label: 'settings.glass_intensity' },
];

/** Request fields on the top level; the rest sit under "Advanced sampling". */
export const REQUEST_MAIN_FIELDS: readonly GenerationField[] = ['max_tokens', 'temperature', 'top_p', 'top_k'];
export const REQUEST_ADVANCED_FIELDS: readonly GenerationField[] = GENERATION_FIELDS.filter((field) => !REQUEST_MAIN_FIELDS.includes(field));
const requestRow = (field: GenerationField): StaticRow => ({ anchor: `requests.${field}`, label: `settings.live.default_${field}` as StringKey, raw: field });
export const REQUEST_ROWS: readonly StaticRow[] = [...REQUEST_MAIN_FIELDS.map(requestRow), { anchor: 'requests.reset', label: 'settings.generation.reset_open' }];
export const REQUEST_ADVANCED_ROWS: readonly StaticRow[] = REQUEST_ADVANCED_FIELDS.map(requestRow);

export const MODEL_SELECTOR_ROW = (section: 'model' | 'server'): StaticRow => ({ anchor: `${section}.selector`, label: 'settings.server.model', description: 'settings.server.model.hint' });
export const PROFILE_ROWS: readonly StaticRow[] = [
  { anchor: 'profile.scope', label: 'settings.profile.scope' },
  { anchor: 'profile.ctx_size', label: 'settings.profile.ctx_size', description: 'settings.profile.ctx_hint', raw: 'ctx_size' },
  { anchor: 'profile.n_parallel', label: 'settings.profile.n_parallel', description: 'settings.profile.parallel_hint', raw: 'n_parallel' },
  { anchor: 'profile.kv_cache_mode', label: 'settings.profile.kv_cache_mode', raw: 'kv_cache_mode' },
  { anchor: 'profile.cli', label: 'settings.profile.show_cli', description: 'settings.profile.cli' },
  { anchor: 'profile.transfer', label: 'settings.profile.transfer', description: 'settings.profile.transfer.label' },
  { anchor: 'profile.reset', label: 'settings.profile.reset_open', description: 'settings.profile.reset.body' },
];
export const CONTEXT_ROWS: readonly StaticRow[] = [
  { anchor: 'server.n_ctx', label: 'settings.server.context.n_ctx', raw: 'n_ctx' },
  { anchor: 'server.slots', label: 'settings.server.context.slots', raw: 'total_slots' },
  { anchor: 'server.kv_mode', label: 'settings.server.context.kv_mode', raw: 'kv_cache_mode' },
  { anchor: 'server.context_check', label: 'settings.context_check.label', description: 'settings.context_check.hint' },
];
export const SERVER_DETAIL_ROWS: readonly StaticRow[] = [
  { anchor: 'server.geometry', label: 'settings.server.context.geometry', description: 'settings.server.context.source' },
  { anchor: 'server.reasons', label: 'settings.server.startup.reasons' },
];

/** Each level's title and the drill row that opens it. */
export const LEVEL_TITLE: Readonly<Record<SettingsLevel, StringKey>> = {
  'appearance.glass': 'settings.level.glass',
  'requests.advanced': 'settings.level.requests_advanced',
  'model.live.dry': 'settings.live.group.dry',
  'model.live.diffusion': 'settings.live.group.diffusion',
  'model.live.template': 'settings.live.group.template',
  'model.live.other': 'settings.live.group.other',
  'server.details': 'settings.level.server_details',
};
export const LEVEL_DESCRIPTION: Readonly<Partial<Record<SettingsLevel, StringKey>>> = {
  'appearance.glass': 'settings.level.glass.description',
  'requests.advanced': 'settings.level.requests_advanced.description',
  'server.details': 'settings.level.server_details.description',
};
export const LIVE_GROUP_LEVEL: Readonly<Record<Exclude<LiveSettingGroup, 'sampling'>, SettingsLevel>> = { dry: 'model.live.dry', diffusion: 'model.live.diffusion', template: 'model.live.template', other: 'model.live.other' };
/** The level a live setting sits on: Sampling is the top level, every other group one level in. */
export const liveLevel = (name: string): SettingsLevel | null => { const group = liveSettingGroup(name); return group === 'sampling' ? null : LIVE_GROUP_LEVEL[group]; };

/** One searchable row. */
export interface IndexEntry {
  readonly anchor: string;
  readonly section: SettingsSection;
  readonly level: SettingsLevel | null;
  /** The label in each locale (a row without a catalog label carries its raw name in both). */
  readonly label: Readonly<Record<Locale, string>>;
  readonly description: Readonly<Record<Locale, string>> | null;
  readonly raw: string | null;
  /** Rendered only while the selected model is Ready and observed. */
  readonly needsModel: boolean;
}

const both = (key: StringKey): Record<Locale, string> => ({ en: t('en', key), ko: t('ko', key) });
const fromStatic = (section: SettingsSection, level: SettingsLevel | null, needsModel: boolean) => (row: StaticRow): IndexEntry => ({ anchor: row.anchor, section, level, label: both(row.label), description: row.description ? both(row.description) : null, raw: row.raw ?? null, needsModel });
const drill = (section: SettingsSection, level: SettingsLevel, needsModel: boolean): IndexEntry => ({ anchor: drillAnchor(level), section, level: null, label: both(LEVEL_TITLE[level]), description: LEVEL_DESCRIPTION[level] ? both(LEVEL_DESCRIPTION[level]) : null, raw: null, needsModel });

/** Every row that exists without a server read. */
export const STATIC_INDEX: readonly IndexEntry[] = [
  ...APPEARANCE_ROWS.map(fromStatic('appearance', null, false)),
  drill('appearance', 'appearance.glass', false),
  ...APPEARANCE_GLASS_ROWS.map(fromStatic('appearance', 'appearance.glass', false)),
  ...REQUEST_ROWS.map(fromStatic('requests', null, false)),
  drill('requests', 'requests.advanced', false),
  ...REQUEST_ADVANCED_ROWS.map(fromStatic('requests', 'requests.advanced', false)),
  fromStatic('model', null, false)(MODEL_SELECTOR_ROW('model')),
  ...PROFILE_ROWS.map(fromStatic('model', null, false)),
  fromStatic('server', null, false)(MODEL_SELECTOR_ROW('server')),
  ...CONTEXT_ROWS.map(fromStatic('server', null, true)),
  drill('server', 'server.details', true),
  ...SERVER_DETAIL_ROWS.map(fromStatic('server', 'server.details', true)),
];

const startupValue = (spec: SettingSpec, current: Readonly<Record<string, unknown>>): unknown => Object.hasOwn(current, spec.name) ? current[spec.name] : spec.default;

/** Live and startup rows of the last-read schema. A name without a catalog label is searchable by its raw name. */
export function schemaIndex(response: SettingsResponse | null): IndexEntry[] {
  if (response === null) return [];
  const entries: IndexEntry[] = [];
  const levels = new Set<SettingsLevel>();
  for (const spec of response.schema) {
    if (spec.mutable) {
      const level = liveLevel(spec.name);
      if (level !== null) levels.add(level);
      const label = { en: settingLabel('en', spec.name).label, ko: settingLabel('ko', spec.name).label };
      entries.push({ anchor: `live.${spec.name}`, section: 'model', level, label, description: { en: settingHelp('en', spec), ko: settingHelp('ko', spec) }, raw: spec.name, needsModel: true });
    } else {
      const value = startupValue(spec, response.current);
      const labels = LOCALES.map((locale) => hasUnknownSpelling(value, [spec.name]) ? null : startupLabel(locale, [spec.name]));
      // A value the catalog cannot label is shown under its raw name in the details level.
      if (labels[0] === null || labels[1] === null) entries.push({ anchor: 'server.other', section: 'server', level: 'server.details', label: { en: spec.name, ko: spec.name }, description: both('settings.server.startup.other'), raw: spec.name, needsModel: true });
      else entries.push({ anchor: `startup.${spec.name}`, section: 'server', level: null, label: { en: labels[0], ko: labels[1] }, description: both('settings.live.startup'), raw: spec.name, needsModel: true });
    }
  }
  for (const level of levels) entries.push(drill('model', level, true));
  return entries;
}

const normalize = (text: string): string => text.normalize('NFKC').toLocaleLowerCase();
// Each entry's normalized text, computed once per entry rather than on every keystroke (server help text is unbounded).
const haystacks = new WeakMap<IndexEntry, { readonly label: string; readonly all: string }>();
function haystack(entry: IndexEntry): { readonly label: string; readonly all: string } {
  let cached = haystacks.get(entry);
  if (cached === undefined) {
    const label = normalize(`${entry.label.en} ${entry.label.ko} ${entry.raw ?? ''}`);
    cached = { label, all: `${label} ${normalize(entry.description ? `${entry.description.en} ${entry.description.ko}` : '')}` };
    haystacks.set(entry, cached);
  }
  return cached;
}

/**
 * Entries whose labels, descriptions (either locale) or raw key contain every word of the query,
 * in the order the results list shows them: by tab, then label matches first within a tab, so the
 * first result Enter picks and the first one Down reaches are the one shown first.
 */
export function searchSettings(query: string, entries: readonly IndexEntry[]): IndexEntry[] {
  const terms = normalize(query).split(/\s+/).filter(Boolean);
  if (terms.length === 0) return [];
  const scored: { entry: IndexEntry; rank: number; order: number }[] = [];
  entries.forEach((entry, order) => {
    const { label, all } = haystack(entry);
    if (!terms.every((term) => all.includes(term))) return;
    scored.push({ entry, rank: terms.every((term) => label.includes(term)) ? 0 : 1, order });
  });
  // One result per anchor (the details level lists every unlabelled startup value under one row).
  const seen = new Set<string>();
  const tab = (entry: IndexEntry): number => SETTINGS_SECTIONS.indexOf(entry.section);
  return scored.sort((a, b) => tab(a.entry) - tab(b.entry) || a.rank - b.rank || a.order - b.order).map(({ entry }) => entry).filter((entry) => { const key = `${entry.section}:${entry.anchor}`; if (seen.has(key)) return false; seen.add(key); return true; });
}
