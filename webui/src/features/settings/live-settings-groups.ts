// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import type { SettingSpec } from '../../api/settings';
import type { StringKey } from '../../i18n/catalog';

export type LiveSettingGroup = 'sampling' | 'dry' | 'diffusion' | 'template' | 'other';
export const GROUP_ORDER: readonly LiveSettingGroup[] = ['sampling', 'dry', 'diffusion', 'template', 'other'];
export const GROUP_LABEL: Readonly<Record<LiveSettingGroup, StringKey>> = { sampling: 'settings.live.group.sampling', dry: 'settings.live.group.dry', diffusion: 'settings.live.group.diffusion', template: 'settings.live.group.template', other: 'settings.live.group.other' };

/** Group by name prefix, never by a fixed list: the schema may hold up to 256 entries and grow. */
export function liveSettingGroup(name: string): LiveSettingGroup {
  if (name.startsWith('default_dry_')) return 'dry';
  if (name.startsWith('default_')) return 'sampling';
  if (name.startsWith('diffusion_')) return 'diffusion';
  if (name === 'chat_template_kwargs' || name === 'lang_bias_config' || name.includes('template') || name.includes('bias')) return 'template';
  return 'other';
}
export function groupLiveSettings(specs: readonly SettingSpec[]): { group: LiveSettingGroup; specs: SettingSpec[] }[] {
  return GROUP_ORDER.map((group) => ({ group, specs: specs.filter((spec) => liveSettingGroup(spec.name) === group) })).filter((entry) => entry.specs.length > 0);
}
