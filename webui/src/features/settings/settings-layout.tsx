// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The Settings grammar: a section is a heading over one-setting rows; a row holds the label, a
// description only when it adds something, and the control on the inline end (stacked below a
// 38 rem panel width, a container query in settings.css). Advanced settings sit one drill-down
// level in: a drill row opens the level in place of the section's top level, and Back returns.
import React, { createContext, useContext, useEffect, useId, useRef } from 'react';
import { Button, Icon, RowButton, Toggle } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';

/** A drill-down level inside one Settings tab. Levels are not in the hash: Back leaves Settings, as for tabs. */
export type SettingsLevel = 'appearance.glass' | 'requests.advanced' | 'model.live.dry' | 'model.live.diffusion' | 'model.live.template' | 'model.live.other' | 'server.details';

/** The DOM id of a row's search anchor; search moves focus to the first control inside it. */
export const rowAnchorId = (anchor: string): string => `settings-row-${anchor.replace(/[^A-Za-z0-9_-]/g, '-')}`;
/** The anchor of the drill row that opens a level, where focus returns on Back. */
export const drillAnchor = (level: SettingsLevel): string => `drill.${level}`;

interface LevelContextValue { readonly level: SettingsLevel | null; readonly open: (level: SettingsLevel) => void; readonly back: () => void }
const LevelContext = createContext<LevelContextValue>({ level: null, open: () => undefined, back: () => undefined });
export const SettingsLevelProvider = LevelContext.Provider;
export function useSettingsLevel(): LevelContextValue { return useContext(LevelContext); }

/** A header switch for a section that has an on/off of its own; it sits beside the heading, not in a row. */
export interface SectionSwitch { readonly label: string; readonly checked: boolean; readonly onChange: (checked: boolean) => void; readonly disabled?: boolean; readonly testId?: string }

/** A heading over a list of rows. `quietTitle` keeps the heading for assistive technology only, where the tab above already says it. `help` and `actions` sit in the header row; so does `toggle`, a section's own on/off. */
export function SettingsSection(props: { title: string; quietTitle?: boolean; help?: React.ReactNode; toggle?: SectionSwitch; actions?: React.ReactNode; status?: React.ReactNode; children?: React.ReactNode; className?: string; testId?: string; headingRef?: React.Ref<HTMLHeadingElement>; hidden?: boolean }): React.JSX.Element {
  const titleId = useId();
  return (
    <section className={['settings-section', props.className].filter(Boolean).join(' ')} aria-labelledby={titleId} data-testid={props.testId} hidden={props.hidden}>
      <div className={props.quietTitle ? 'sr-only' : 'settings-section-header'}>
        <div className="settings-section-heading">
          <h2 id={titleId} ref={props.headingRef} tabIndex={props.headingRef ? -1 : undefined}>{props.title}</h2>
          {props.help}
        </div>
        {props.toggle ? <span className="settings-section-switch"><Toggle label={props.toggle.label} checked={props.toggle.checked} onChange={props.toggle.onChange} disabled={props.toggle.disabled} testId={props.toggle.testId} /></span> : null}
        {props.actions ? <div className="control-row settings-actions">{props.actions}</div> : null}
      </div>
      {props.status}
      {props.children === undefined ? null : <div className="settings-rows">{props.children}</div>}
    </section>
  );
}

/** One setting: its control (a Field, Select, Toggle or number field) laid out as label and description, then the control at the inline end. */
export function SettingRow(props: { anchor: string; children: React.ReactNode; wide?: boolean; hidden?: boolean }): React.JSX.Element {
  return <div className="settings-row" id={rowAnchorId(props.anchor)} data-setting-row={props.anchor} data-wide={props.wide || undefined} hidden={props.hidden}>{props.children}</div>;
}

/** A row whose control is an action (a button that opens a dialog or a confirmation): what it does on the start side, the button on the end. */
export function ActionRow(props: { anchor: string; description?: string; children: React.ReactNode; hidden?: boolean }): React.JSX.Element {
  return <SettingRow anchor={props.anchor} hidden={props.hidden}><div className="settings-row-action">{props.description ? <small data-tone="hint">{props.description}</small> : null}<div className="settings-row-control">{props.children}</div></div></SettingRow>;
}

/** A row that opens a drill-down level: label and description on the start side, a chevron on the end. */
export function DrillRow(props: { level: SettingsLevel; label: string; description?: string; hidden?: boolean }): React.JSX.Element {
  const { open } = useSettingsLevel();
  const descriptionId = useId();
  return (
    <div className="settings-row settings-row-drill" id={rowAnchorId(drillAnchor(props.level))} data-setting-row={drillAnchor(props.level)} hidden={props.hidden}>
      <RowButton className="settings-drill" aria-describedby={props.description ? descriptionId : undefined} data-testid={`settings-drill-${props.level.replace(/\./g, '-')}`} onClick={() => open(props.level)}>
        <span className="settings-drill-text"><span className="settings-drill-label">{props.label}</span>{props.description ? <small id={descriptionId}>{props.description}</small> : null}</span>
        <Icon name="forward" />
      </RowButton>
    </div>
  );
}

/** The top of a drill-down level: Back to the tab's top level, then the level's heading, which takes focus when the level opens. */
export function LevelHeader(props: { locale: Locale; parent: string; title: string; hidden?: boolean }): React.JSX.Element {
  const { back } = useSettingsLevel();
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (!props.hidden && !heading.current?.closest('[hidden]')) heading.current?.focus({ preventScroll: true }); }, [props.hidden]);
  return (
    <div className="settings-level-header" hidden={props.hidden}>
      <Button icon="back" onClick={back} data-testid="settings-level-back">{t(props.locale, 'settings.level.back', { section: props.parent })}</Button>
      <h2 ref={heading} tabIndex={-1}>{props.title}</h2>
    </div>
  );
}
