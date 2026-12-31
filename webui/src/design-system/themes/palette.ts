// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Portions of this file are derived from backend.ai-go
// (https://github.com/lablup/backend.ai-go), Copyright 2025-2026 Lablup Inc.,
// licensed under the Apache License, Version 2.0. See the top-level NOTICE file.
//
// The product palette as Astryx tokens, shared by the two theme sources
// (mlxcel.theme.ts, glass.theme.ts), plus the type scale and the two shadows of
// docs/webui/design-system.md. Read only by `astryx theme build`; the app
// imports the built modules under ./built/, never this file.
import type { DefineThemeInput } from '@lablup/ui-common/theme';

/** A `[light, dark]` pair; `astryx theme build` turns it into `light-dark(light, dark)`. */
type Pair = [light: string, dark: string];

/**
 * The values a product family chooses, named after the roles in the palette
 * table of docs/webui/design-system.md. Every Astryx role below derives from them.
 */
export interface ProductPalette {
  /** Background layout: the page canvas behind the shell (body). */
  layout: Pair;
  /** Background container: cards, tables, fields and panels on the canvas. */
  container: Pair;
  /** Background elevated: popovers, menus, dialogs, toasts. Always opaque. */
  elevated: Pair;
  text: Pair;
  textSecondary: Pair;
  /** The lowest text step. Only on the three background tiers, never on a fill. */
  textTertiary: Pair;
  border: Pair;
  /** The hairline around cards on the canvas and between rows. */
  borderSecondary: Pair;
  /** Recessed fills: tab strips, progress tracks, the neutral secondary button. */
  fillSecondary: Pair;
  /** The accent for borders, the focus ring and fills that carry no text. */
  accent: Pair;
  /** The solid fill under a label (primary button, checked control); its label is `onAccent`. */
  accentSolid: Pair;
  /** Links and accent text; reaches 4.5:1 on every background tier. */
  accentText: Pair;
  onAccent: Pair;
  /** Hover tint over any surface. */
  hover: Pair;
  /** Selected-row and accent-muted tint. */
  selection: Pair;
  info: Pair;
  infoMuted: Pair;
  success: Pair;
  successMuted: Pair;
  warning: Pair;
  warningMuted: Pair;
  /** Error fills, icons and borders. */
  error: Pair;
  /** Error as text; reaches 4.5:1 on every background tier and on `errorMuted`. */
  errorText: Pair;
  errorMuted: Pair;
  /** The label on a solid status fill (error, success, warning). */
  onStatus: Pair;
  /** The modal dialog and navigation sheet scrim. */
  scrim: Pair;
}

/**
 * The bundled fonts (../fonts/fonts.css), each followed by the local stand-in its text shows in
 * until the file arrives, then by the system font for the characters neither holds.
 */
const TEXT_FONT = { family: 'Ubuntu Sans', fallbacks: 'Pretendard, "WebUI Latin Fallback", "WebUI Korean Fallback", "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans KR", "Noto Sans CJK KR", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif' };

/** One family for every role. Headings get 500 from the `--text-heading-*-weight` tokens; the sizes and line heights are `TYPE_SCALE`. */
export const productTypography: DefineThemeInput['typography'] = {
  body: TEXT_FONT,
  heading: TEXT_FONT,
  code: { family: 'Ubuntu Sans Mono', fallbacks: '"WebUI Mono Fallback", Pretendard, "WebUI Korean Fallback", "Apple SD Gothic Neo", "Malgun Gothic", ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace' },
};

/**
 * The contract's type scale on Astryx's size tokens. The root is 0.875rem, so
 * each value computes to 7/8 of its nominal size: headings 2 / 1.5 / 1.25 / 1 /
 * 0.875 rem (Astryx headings 1 to 5 read 2xl, xl, lg, base and sm), 1rem names
 * and values, 0.875rem supporting text, 0.75rem captions and validation messages.
 */
const TYPE_SCALE = {
  '--font-size-xs': '0.75rem',
  '--font-size-sm': '0.875rem',
  '--font-size-base': '1rem',
  '--font-size-lg': '1.25rem',
  '--font-size-xl': '1.5rem',
  '--font-size-2xl': '2rem',
  '--text-body-leading': '1.5715',
  '--text-label-leading': '1.5715',
  '--text-supporting-leading': '1.5715',
  '--text-heading-1-leading': '1.25',
  '--text-heading-2-leading': '1.25',
  '--text-heading-3-leading': '1.25',
  '--text-heading-4-leading': '1.25',
  '--text-heading-5-leading': '1.25',
  '--text-heading-6-leading': '1.25',
  '--text-heading-1-weight': 'var(--font-weight-medium)',
  '--text-heading-2-weight': 'var(--font-weight-medium)',
  '--text-heading-3-weight': 'var(--font-weight-medium)',
  '--text-heading-4-weight': 'var(--font-weight-medium)',
  '--text-heading-5-weight': 'var(--font-weight-medium)',
  '--text-heading-6-weight': 'var(--font-weight-medium)',
} as const;

/**
 * The neutral theme enlarges its type scale for a compact coarse-pointer
 * screen; the contract has one scale, so the same values are written there
 * again (adaptation rules apply in order and a later match wins).
 */
export const productAdaptations: DefineThemeInput['adaptations'] = {
  rules: [{ when: { width: { below: 'lg' }, pointer: 'coarse' }, value: { tokens: TYPE_SCALE } }],
};

/** One shadow layer whose color alpha differs between the schemes (light-dark() takes colors only). */
const layer = (geometry: string, light: number, dark: number): string => `${geometry} light-dark(rgba(0, 0, 0, ${light}), rgba(0, 0, 0, ${dark}))`;

/** The two shadows on Astryx's low and medium shadow tokens: resting and raised. */
const SHADOWS = {
  '--shadow-low': [layer('0 1px 2px 0', 0.03, 0.15), layer('0 1px 6px -1px', 0.02, 0.1), layer('0 2px 4px 0', 0.02, 0.1)].join(', '),
  '--shadow-med': [layer('0 6px 16px 0', 0.08, 0.2), layer('0 3px 6px -4px', 0.12, 0.24), layer('0 9px 28px 8px', 0.05, 0.15)].join(', '),
} as const;

/** Astryx's semantic roles, each set from the product role that means the same thing. */
export function productTokens(palette: ProductPalette): NonNullable<DefineThemeInput['tokens']> {
  return {
    ...TYPE_SCALE,
    ...SHADOWS,
    '--color-background-body': palette.layout,
    '--color-background-surface': palette.container,
    '--color-background-card': palette.container,
    '--color-background-popover': palette.elevated,
    '--color-background-muted': palette.fillSecondary,
    '--color-text-primary': palette.text,
    '--color-text-secondary': palette.textSecondary,
    '--color-icon-primary': palette.text,
    '--color-icon-secondary': palette.textSecondary,
    '--color-border': palette.border,
    '--color-accent': palette.accentSolid,
    '--color-on-accent': palette.onAccent,
    '--color-accent-muted': palette.selection,
    '--color-text-accent': palette.accentText,
    '--color-icon-accent': palette.accentText,
    '--focus-outline-color': palette.accent,
    '--color-overlay-hover': palette.hover,
    '--color-overlay': palette.scrim,
    '--color-info': palette.info,
    '--color-info-muted': palette.infoMuted,
    '--color-text-info': palette.info,
    '--color-icon-info': palette.info,
    '--color-border-info': palette.info,
    '--color-warning': palette.warning,
    '--color-warning-muted': palette.warningMuted,
    '--color-text-warning': palette.warning,
    '--color-icon-warning': palette.warning,
    '--color-border-warning': palette.warning,
    '--color-on-warning': palette.onStatus,
    '--color-error': palette.error,
    '--color-error-muted': palette.errorMuted,
    '--color-text-error': palette.errorText,
    '--color-icon-error': palette.errorText,
    '--color-border-error': palette.error,
    '--color-on-error': palette.onStatus,
    '--color-success': palette.success,
    '--color-success-muted': palette.successMuted,
    '--color-text-success': palette.success,
    '--color-icon-success': palette.success,
    '--color-border-success': palette.success,
    '--color-on-success': palette.onStatus,
  };
}

/**
 * Theme-local values: the neutral theme's own status fills (which Astryx
 * components use for solid accent, success and error fills), and, as
 * `--mx-color-*`, the palette roles Astryx has no token for.
 */
export function productLocalTokens(palette: ProductPalette): NonNullable<DefineThemeInput['localTokens']> {
  return {
    '--astryx-theme-neutral-color-status-fill-accent': palette.accentSolid,
    '--astryx-theme-neutral-color-status-fill-success': palette.success,
    '--astryx-theme-neutral-color-status-fill-error': palette.error,
    '--astryx-theme-neutral-color-status-muted-accent': palette.selection,
    '--mx-color-text-tertiary': palette.textTertiary,
    '--mx-color-border-secondary': palette.borderSecondary,
    '--mx-color-accent': palette.accent,
  };
}
