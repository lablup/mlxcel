import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import designGrammar from './scripts/eslint-design-grammar.mjs';

export default tseslint.config(
  js.configs.recommended,
  ...tseslint.configs.strict,
  {
    ignores: ['dist/**', '.playwright-dist/**', 'playwright-report/**', 'test-results/**', '../src/webui/assets/**', 'node_modules/**', 'src/design-system/themes/built/**'],
  },
  {
    files: ['**/*.{ts,tsx}'],
    languageOptions: {
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
  },
  {
    // Astryx is reached only through @lablup/ui-common (which mirrors @astryxdesign/core/<X> as
    // @lablup/ui-common/<X> and lab as @lablup/ui-common/lab), so one copy of core serves the
    // whole app and its theme and layer contexts.
    files: ['**/*.{ts,tsx,js,jsx,mjs,cjs}'],
    rules: {
      'no-restricted-imports': ['error', { patterns: [{ group: ['@astryxdesign/*'], message: 'Import Astryx through @lablup/ui-common/<Component> (or @lablup/ui-common/lab).' }] }],
      'no-restricted-syntax': [
        'error',
        { selector: "ImportExpression[source.value=/^@astryxdesign\\//]", message: 'Import Astryx through @lablup/ui-common.' },
        { selector: "CallExpression[callee.name='require'][arguments.0.value=/^@astryxdesign\\//]", message: 'Import Astryx through @lablup/ui-common.' },
        { selector: "TSImportType[argument.literal.value=/^@astryxdesign\\//]", message: 'Import Astryx through @lablup/ui-common.' },
      ],
    },
  },
  {
    // Feature modules take controls from design-system/primitives.tsx; package imports live in the
    // design-system/common-*.tsx seam (docs/webui/ui-common.md). Tests included: a feature test
    // that reaches the package directly would pass while the screen it tests could not.
    files: ['src/features/**/*.{ts,tsx}', 'src/gallery.tsx'],
    plugins: { 'design-grammar': designGrammar },
    rules: { 'design-grammar/no-ui-common-in-features': 'error' },
  },
  {
    // Raw controls belong to the design system's primitives. Test files are exempt: they render
    // raw elements as fixtures around the component under test (an opener, a focus target).
    files: ['src/**/*.{ts,tsx}'],
    ignores: ['src/design-system/**', 'src/**/*.test.{ts,tsx}', 'src/test-*.ts'],
    plugins: { 'design-grammar': designGrammar },
    rules: { 'design-grammar/no-raw-controls': 'error' },
  },
  {
    files: ['src/**/*.{ts,tsx}'],
    plugins: { 'design-grammar': designGrammar },
    rules: { 'design-grammar/disable-needs-reason': 'error' },
  },
);
