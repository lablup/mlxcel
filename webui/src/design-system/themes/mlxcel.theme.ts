// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Portions of this file are derived from backend.ai-go
// (https://github.com/lablup/backend.ai-go), Copyright 2025-2026 Lablup Inc.,
// licensed under the Apache License, Version 2.0. See the top-level NOTICE file.
//
// The mlxcel family (the default): the violet-accent neutral palette of
// docs/webui/design-system.md (#3526) as an Astryx theme over the pre-built
// neutral theme. `astryx theme build` compiles this file into
// ./built/mlxcel.{css,js,d.ts}; `pnpm run check:themes` fails when those are stale.
// The default export is a plain config, not a defineTheme() call: the CLI resolves
// it, and its icon resolver only recognizes Astryx core's own defineTheme import.
import type { DefineThemeInput } from '@lablup/ui-common/theme';
import { neutralTheme } from '@lablup/ui-common/theme/neutral/built';
import { productAdaptations, productLocalTokens, productTokens, productTypography, type ProductPalette } from './palette';

export const mlxcelPalette: ProductPalette = {
  layout: ['#fbfbfd', '#0d0b16'],
  container: ['#ffffff', '#15121f'],
  elevated: ['#ffffff', '#1c1829'],
  text: ['#141414', '#ffffff'],
  textSecondary: ['#595959', '#b3b3b3'],
  textTertiary: ['#737373', '#8c8c8c'],
  border: ['#dcdce4', '#3a3352'],
  borderSecondary: ['#ebebf0', '#29233b'],
  fillSecondary: ['#f2f2f6', '#231d33'],
  fillTertiary: ['#f7f7fa', '#19152a'],
  fillQuaternary: ['#fafafc', 'rgba(255, 255, 255, 0.04)'],
  accent: ['#8b5cf6', '#a78bfa'],
  // #8b5cf6 reaches only 4.23:1 under white and 4.35:1 under #141414, so a
  // label never sits on it: solid fills under text use the accent-text violet.
  accentSolid: ['#7c3aed', '#a78bfa'],
  accentHover: ['#7c3aed', '#9575fa'],
  accentText: ['#7c3aed', '#a78bfa'],
  onAccent: ['#ffffff', '#141414'],
  hover: ['rgba(20, 20, 40, 0.05)', 'rgba(255, 255, 255, 0.06)'],
  selection: ['rgba(139, 92, 246, 0.10)', 'rgba(167, 139, 250, 0.16)'],
  info: ['#0066cc', '#009bdd'],
  infoMuted: ['#e8f1fb', 'rgba(0, 155, 221, 0.14)'],
  success: ['#007a63', '#03a487'],
  successMuted: ['#e6f4f1', 'rgba(3, 164, 135, 0.14)'],
  warning: ['#9a5d00', '#d89614'],
  warningMuted: ['#fbf2e3', 'rgba(216, 150, 20, 0.14)'],
  error: ['#c82333', '#dc4446'],
  errorText: ['#c82333', '#e46d6f'],
  errorMuted: ['#fbeaec', 'rgba(220, 68, 70, 0.14)'],
  onStatus: ['#ffffff', '#0d0b16'],
  scrim: ['rgba(13, 11, 22, 0.45)', 'rgba(0, 0, 0, 0.6)'],
};

export default {
  name: 'mlxcel',
  extends: neutralTheme,
  typography: productTypography,
  tokens: productTokens(mlxcelPalette),
  adaptations: productAdaptations,
  localTokens: productLocalTokens(mlxcelPalette),
} satisfies DefineThemeInput;
