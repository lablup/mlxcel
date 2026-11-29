// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
/**
 * The WebUI's design-grammar lint rules (#3525), a local ESLint plugin that
 * eslint.config.js applies by path:
 *
 *   design-grammar/no-ui-common-in-features
 *       A feature module (src/features/**, src/gallery.tsx) imports
 *       @lablup/ui-common, in any form: a static, dynamic, re-export, require
 *       or type import of the root or any subpath. Features take controls
 *       from src/design-system/primitives.tsx; package imports live in the
 *       src/design-system/common-*.tsx adapter seam (docs/webui/ui-common.md).
 *
 *   design-grammar/no-raw-controls
 *       A raw <button>, <select>, <dialog> or checkbox <input> outside
 *       src/design-system/ (JSX, or React.createElement with that tag). The
 *       primitives own focus, sizing, hit targets and the modal layer stack;
 *       a hand-rolled control drifts from all of them.
 *
 *   design-grammar/disable-needs-reason
 *       An eslint-disable comment that silences one of the rules above
 *       without a reason after ` -- `, including one that names no rule
 *       (which disables every rule, these included).
 *
 * A justified exception is an `eslint-disable-next-line <rule> -- <reason>`
 * comment; the reason is what review reads.
 */

const UI_COMMON = /^@lablup\/ui-common(?:\/|$)/;
const RAW_TAGS = new Set(['button', 'select', 'dialog']);

function literalValue(node) {
  if (!node) return undefined;
  if (node.type === 'Literal') return node.value;
  if (node.type === 'JSXExpressionContainer') return literalValue(node.expression);
  if (node.type === 'TemplateLiteral' && node.expressions.length === 0) return node.quasis[0]?.value.cooked;
  return undefined;
}

const noUiCommonInFeatures = {
  meta: {
    type: 'problem',
    docs: { description: 'Feature modules take controls from design-system/primitives.tsx, never from @lablup/ui-common.' },
    messages: { feature: 'Feature modules import controls from src/design-system/primitives.tsx, not {{source}}. Add or extend an adapter in src/design-system/common-*.tsx instead.' },
    schema: [],
  },
  create(context) {
    const check = (node, source) => {
      const value = literalValue(source);
      if (typeof value === 'string' && UI_COMMON.test(value)) context.report({ node, messageId: 'feature', data: { source: value } });
    };
    return {
      ImportDeclaration: (node) => check(node, node.source),
      ExportNamedDeclaration: (node) => check(node, node.source),
      ExportAllDeclaration: (node) => check(node, node.source),
      ImportExpression: (node) => check(node, node.source),
      TSImportType: (node) => check(node, node.argument?.type === 'TSLiteralType' ? node.argument.literal : node.argument),
      TSExternalModuleReference: (node) => check(node, node.expression),
      CallExpression: (node) => {
        if (node.callee.type === 'Identifier' && node.callee.name === 'require') check(node, node.arguments[0]);
      },
    };
  },
};

const noRawControls = {
  meta: {
    type: 'problem',
    docs: { description: 'No raw <button>, <select>, <dialog> or checkbox <input> outside src/design-system/.' },
    messages: {
      raw: 'Raw <{{tag}}> outside src/design-system/: use {{primitive}} from src/design-system/primitives.tsx, which owns focus, sizing and hit targets.',
    },
    schema: [],
  },
  create(context) {
    const primitive = { button: 'Button, IconButton or RowButton', select: 'Select', dialog: 'Dialog or ConfirmDialog', checkbox: 'Toggle' };
    const report = (node, tag) => context.report({ node, messageId: 'raw', data: { tag: tag === 'checkbox' ? 'input type="checkbox"' : tag, primitive: primitive[tag] } });
    return {
      JSXOpeningElement(node) {
        if (node.name.type !== 'JSXIdentifier') return;
        const tag = node.name.name;
        if (RAW_TAGS.has(tag)) {
          report(node, tag);
          return;
        }
        if (tag === 'input') {
          const type = node.attributes.find((attribute) => attribute.type === 'JSXAttribute' && attribute.name.name === 'type');
          if (type && String(literalValue(type.value)).toLowerCase() === 'checkbox') report(node, 'checkbox');
        }
      },
      CallExpression(node) {
        const callee = node.callee;
        const isCreateElement = (callee.type === 'Identifier' && callee.name === 'createElement') || (callee.type === 'MemberExpression' && callee.property.type === 'Identifier' && callee.property.name === 'createElement');
        if (!isCreateElement) return;
        const tag = literalValue(node.arguments[0]);
        if (typeof tag === 'string' && RAW_TAGS.has(tag)) report(node, tag);
        else if (tag === 'input') {
          const props = node.arguments[1];
          const type = props?.type === 'ObjectExpression' && props.properties.find((prop) => prop.type === 'Property' && !prop.computed && (prop.key.name === 'type' || prop.key.value === 'type'));
          if (type && String(literalValue(type.value)).toLowerCase() === 'checkbox') report(node, 'checkbox');
        }
      },
    };
  },
};

const disableNeedsReason = {
  meta: {
    type: 'problem',
    docs: { description: 'A comment that disables a design-grammar rule states why.' },
    messages: { reason: 'This comment disables a design-grammar rule (or, naming no rule, every rule) without a reason; write it as `eslint-disable-next-line <rule> -- <reason>`.' },
    schema: [],
  },
  create(context) {
    return {
      Program() {
        for (const comment of context.sourceCode.getAllComments()) {
          const directive = /^eslint-disable(?:-next-line|-line)?(?:\s+([\s\S]*))?$/.exec(comment.value.trim());
          if (!directive) continue;
          const [rules, reason] = (directive[1] ?? '').split(/\s--\s/);
          // A directive that names no rule disables every rule, the design-grammar ones included.
          const silencesGrammar = rules.trim() === '' || rules.includes('design-grammar/');
          if (silencesGrammar && (!reason || reason.trim().length === 0)) context.report({ loc: comment.loc, messageId: 'reason' });
        }
      },
    };
  },
};

export default { meta: { name: 'design-grammar' }, rules: { 'no-ui-common-in-features': noUiCommonInFeatures, 'no-raw-controls': noRawControls, 'disable-needs-reason': disableNeedsReason } };
