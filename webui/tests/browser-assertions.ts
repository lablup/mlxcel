import { AxeBuilder } from '@axe-core/playwright';
import { expect, type Locator, type Page } from '@playwright/test';

// Asserts Chromium's actual accessibility tree for the gallery empty state's heading:
// a level-two heading named by its visible title.
export async function expectEmptyStateHeading(page: Page): Promise<void> {
  const selector = '[data-testid="gallery-empty"] .astryx-empty-state-title';
  const heading = page.locator(selector);
  await expect(heading).toBeVisible();
  await expect(heading).toHaveJSProperty('tagName', 'H2');
  const name = await heading.innerText();
  const session = await page.context().newCDPSession(page);
  try {
    const { root } = await session.send('DOM.getDocument');
    const { nodeId } = await session.send('DOM.querySelector', { nodeId: root.nodeId, selector });
    expect(nodeId).toBeGreaterThan(0);
    const { nodes } = await session.send('Accessibility.getPartialAXTree', { nodeId, fetchRelatives: false });
    expect(nodes).toHaveLength(1);
    expect(nodes[0].ignored).toBe(false);
    expect(nodes[0].role?.value).toBe('heading');
    expect(nodes[0].name?.value).toBe(name);
    expect(nodes[0].properties?.find((property) => property.name === 'level')?.value.value).toBe(2);
  } finally {
    await session.detach();
  }
}

export async function expectDataTableColumnsVisible(page: Page): Promise<void> {
  const metrics = await page.locator('.table-card table').evaluate((table) => {
    const element = table as HTMLElement;
    const headers = Array.from(element.querySelectorAll<HTMLElement>('th')).map((header) => header.getBoundingClientRect());
    return {
      overflow: element.scrollWidth - element.clientWidth,
      widths: headers.map((header) => header.width),
    };
  });
  expect(metrics.overflow).toBeLessThanOrEqual(1);
  expect(metrics.widths.length).toBe(3);
  for (const width of metrics.widths) expect(width).toBeGreaterThan(88);
}

export async function pressQuestionShortcut(page: Page): Promise<void> {
  await page.evaluate(() => {
    const target = document.activeElement instanceof HTMLElement ? document.activeElement : document.body;
    target.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true, cancelable: true }));
  });
}

export async function expectAxeClean(page: Page): Promise<void> {
  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']).analyze();
  expect(results.violations).toEqual([]);
}

export async function expectSafeLayout(page: Page): Promise<void> {
  const result = await page.evaluate(() => ({
    overflow: Math.max(document.documentElement.scrollWidth - document.documentElement.clientWidth, ...['.app-shell', '.app-shell [role="main"]'].map((selector) => ((box) => box === null ? 0 : box.scrollWidth - box.clientWidth)(document.querySelector(selector)))),
    unexpectedStyles: Array.from(document.querySelectorAll<HTMLElement>('[style]')).filter((element) => {
      // Screenshot caret cleanup can leave style="". Only trim-empty raw text is inert;
      // do not accept nonempty invalid CSS merely because CSSOM has no properties.
      if ((element.getAttribute('style') ?? '').trim() === '') return false;
      // Library-owned CSSOM only, each kind scoped to the Astryx or ui-common element that writes
      // it; not evidence that production CSP permits it (playwright.csp.config.ts checks that).
      const properties = Array.from(element.style);
      const onlyCustom = (): boolean => properties.some((key) => !key.startsWith('--'));
      // Each property the library writes, with the shape of its value.
      const other = (allowed: Record<string, RegExp>): boolean => properties.some((key) => allowed[key]?.test(element.style.getPropertyValue(key).trim()) !== true);
      // ProgressBar fill: since Astryx 0.7.11 its percentage, motion and indeterminate pulse travel
      // as the bar's own `--_progress-bar-*` custom properties instead of an inline width.
      // The same bar inside a toast (ui-common NotificationStack) reports a task's progress.
      if (element.matches('.ds-progress .astryx-progress-bar-fill, .ds-toast-stack .astryx-progress-bar-fill')) return properties.some((key) => !key.startsWith('--_progress-bar-'));
      // Popover layers (Selector list, Tooltip, TabList keyboard hint): CSS anchor positioning.
      if (element.matches('[popover]')) return properties.some((key) => !(key.startsWith('--') || key.startsWith('position-') || ['margin-block-start', 'margin-block-end', 'margin-inline-start', 'margin-inline-end', 'justify-self', 'align-self'].includes(key)));
      // A popover's anchor: the Selector trigger box, or a Button carrying a tooltip.
      if (element.matches('.astryx-selector, .astryx-button')) return properties.join(',') !== 'anchor-name' || !/^--/.test(element.style.getPropertyValue('anchor-name'));
      // StyleX dynamic values (field and skeleton sizes) travel as custom properties.
      if (element.matches('.astryx-field, .astryx-skeleton')) return onlyCustom();
      // Astryx's text-size probe (theme/dynamicType, 0.7.17): one hidden, empty 1em box on <body>, only where `font: -apple-system-body` is supported (WebKit).
      if (element.matches('body > span[data-astryx-text-size-probe][aria-hidden="true"]:empty')) return element.style.visibility !== 'hidden' || element.style.position !== 'fixed' || element.style.pointerEvents !== 'none' || element.style.inlineSize !== '1em' || element.style.blockSize !== '1em';
      // Slider (ui-common, the glass intensity): thumb and fill positions as its own custom properties. Ahead of the anchor-marker rule, which its empty decorative span also matches.
      if (element.matches('.ds-slider .astryx-slider *')) return properties.some((key) => !(/^--_slider-(?:progress|fill-start|fill-end)$/.test(key) ? /^[\d.]+$/ : /^--_slider-hit-(?:top|bottom|start|end)$/.test(key) ? /^-?[\d.]+px$/ : /^$/).test(element.style.getPropertyValue(key).trim()));
      // A layer's anchor marker: a decorative box placed for CSS anchor positioning. Since Astryx
      // 0.7.11 it carries its `anchor-name` only while its layer is shown.
      if (element.matches('span[aria-hidden="true"]:empty')) {
        const placed = ['left', 'top'].every((key) => /^-?\d+(?:\.\d+)?px$/.test(element.style.getPropertyValue(key)));
        const sorted = properties.slice().sort().join(',');
        if (sorted === 'left,top') return !placed;
        return sorted !== 'anchor-name,left,top' || !placed || !element.style.getPropertyValue('anchor-name').startsWith('--astryx-layer-');
      }
      // Astryx's shared announcer (useAnnounce, 0.7.11): two visually hidden live regions on <body>.
      if (element.matches('body > div[data-astryx-live-region]')) return element.style.cssText !== 'position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0px; overflow: hidden; clip: rect(0px, 0px, 0px, 0px); white-space: nowrap; border: 0px; inset-block-start: 0px; inset-inline-start: 0px; pointer-events: none; user-select: none;';
      // Button loading spinner: its box size, through Astryx's own custom property.
      if (element.matches('.astryx-spinner')) return properties.slice().sort().join(',') !== 'height,width' || ['width', 'height'].some((key) => !/^(?:\d+(?:\.\d+)?px|var\(--_spinner-box-size, \d+px\))$/.test(element.style.getPropertyValue(key)));
      // A table with a fixed column: Astryx's floor, the sum of the fixed widths.
      if (element.matches('table.ds-common-table')) return properties.join(',') !== 'min-width' || !/^\d+px$/.test(element.style.minWidth);
      // Table header cells: a fixed column's width from Astryx's pixel() column width.
      if (element.matches('.ds-common-table th')) return properties.slice().sort().join(',') !== 'min-width,width' || element.style.width !== element.style.minWidth || !/^\d+px$/.test(element.style.width);
      // AppShell: the measured application bar height, read by the sticky side navigation (and Chat's fill).
      if (element.matches('div.astryx-app-shell')) return properties.join(',') !== '--_app-shell-header-height' || !/^\d+(?:\.\d+)?px$/.test(element.style.getPropertyValue('--_app-shell-header-height'));
      // AppShell's navigation drawer (MobileNav): its sheet width as StyleX custom properties.
      if (element.matches('dialog.astryx-mobile-nav > div')) return onlyCustom();
      // Astryx's scroll lock (useScrollLock) on <html> and <body>, only while a surface that holds
      // it is open: MobileNav's drawer or a modal dialog. Since 0.7.11 it also claims
      // `overscroll-behavior-y: none`, so a pull at the page edge cannot scroll the page under it.
      const scrollLockHeld = (): boolean => document.querySelector('dialog.astryx-mobile-nav[open], dialog[open][aria-modal="true"]') !== null;
      if (element === document.documentElement) return !scrollLockHeld() || properties.some((key) => !['overflow', 'overflow-x', 'overflow-y', 'overscroll-behavior-y', 'scrollbar-gutter', 'padding-right', 'padding-inline-end'].includes(key));
      if (element === document.body) return !scrollLockHeld() || properties.some((key) => !['overflow', 'overflow-x', 'overflow-y', 'overscroll-behavior-y', 'position', 'top', 'left', 'right', 'padding-right'].includes(key));
      // NoticeBanner and a toast (both Astryx Banner): the negative margins of the action row (the header's last child, Banner's end area), as StyleX custom properties.
      if (element.matches('.ds-notice .astryx-banner > div:last-child, .ds-toast-stack .astryx-banner > div:last-child')) return onlyCustom();
      // CountBadge's overlay (ui-common): its corner offset, as its own custom properties.
      if (element.matches('.ds-count-badge .uic-count-badge__overlay')) return properties.some((key) => !key.startsWith('--count-badge-offset-'));
      // Switch (ui-common): the hit-area input is centred over the track through `--x-transform`.
      if (element.matches('.toggle .astryx-switch-field input[role="switch"]')) return other({ '--x-transform': /^translate\(-?50%, -50%\)$/ });
      // Markdown (ui-common), an answer in the transcript: a header cell's minimum width, the first number of a list that does not start at one, a task's check mark, and the table's scroll state.
      if (element.matches('.chat-markdown .astryx-table-header-cell')) return other({ '--x-minWidth': /^\d+ch$/ });
      if (element.matches('.chat-markdown ol.astryx-list')) return other({ '--x-counterReset': /^astryx-list -?\d+$/ });
      if (element.matches('.chat-markdown .astryx-checkbox-input input[aria-readonly="true"]')) return other({ '--x-transform': /^translate\(-?50%, -50%\)$/ });
      if (element.matches('.chat-markdown .astryx-table-scroll-wrapper')) return other({ '--x-overflowX': /^(?:auto|clip)$/, '--x-overflowY': /^(?:hidden|clip)$/, 'overscroll-behavior-x': /^(?:auto|contain)$/ });
      if (element.matches('.chat-markdown [data-scroll-content]')) return element.style.cssText !== 'overflow: visible;';
      // Shared SmoothHeight: the measured content height while active. Scoped to the product
      // adapter's class, so an unadapted SmoothHeight use elsewhere cannot pass by class name alone.
      if (element.matches('.uic-smooth-height.ds-smooth-height')) return properties.join(',') !== 'height' || !/^\d+px$/.test(element.style.height);
      return true;
    }).map((element) => `${element.outerHTML.slice(0, 120)} [style: ${element.getAttribute('style')}]`),
    smallTargets: Array.from(document.querySelectorAll<HTMLElement>('button, a[href], input, select, textarea')).filter((element) => {
      const rect = element.getBoundingClientRect();
      const style = window.getComputedStyle(element);
      if ((rect.width === 0 && rect.height === 0) || style.visibility === 'hidden' || style.display === 'none') return false;
      // FileInput (ui-common) keeps its file input out of reach; the button over the box is the target.
      if (element.matches('.ds-file input[type="file"][aria-hidden="true"][tabindex="-1"]')) return false;
      // A task in an answer (ui-common Markdown) shows a read-only check box: a press does nothing there, so it is no target.
      if (element.matches('.chat-markdown input[type="checkbox"][aria-readonly="true"]')) return false;
      // AppShell's skip link is visually hidden until it has focus.
      if (element.matches('[data-testid="skip-to-content"]:not(:focus)')) return false;
      return rect.width < 24 || rect.height < 24;
    }).map((element) => element.outerHTML.slice(0, 80)),
  }));
  expect(result.overflow).toBeLessThanOrEqual(1);
  expect(result.unexpectedStyles).toEqual([]);
  expect(result.smallTargets).toEqual([]);
}

// The header's icon buttons and the route's actions in it (in the bar or its open overflow menu): 44 px targets below 1024 px.
export async function expectCompactToolbarHitTargets(page: Page): Promise<void> {
  const targets = await page.evaluate(() => Array.from(document.querySelectorAll<HTMLElement>('.app-header .ds-icon-button, .app-header .ds-header-actions .ds-button, .app-header .ds-header-actions .ds-common-select .astryx-selector')).filter((element) => {
    const rect = element.getBoundingClientRect();
    const style = window.getComputedStyle(element);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  }).map((element) => {
    const rect = element.getBoundingClientRect();
    return { label: element.getAttribute('aria-label') ?? element.textContent?.trim() ?? element.tagName, width: rect.width, height: rect.height };
  }));
  expect(targets.length).toBeGreaterThanOrEqual(3);
  for (const target of targets) {
    expect(target.width, target.label).toBeGreaterThanOrEqual(44);
    expect(target.height, target.label).toBeGreaterThanOrEqual(44);
  }
}

export async function expectTextScalePanelsReflow(page: Page): Promise<void> {
  const selectors = [
    '.app-shell [role="main"]',
    '.app-header',
    '.app-content-grid',
    '.app-content',
    '.uic-page-layout',
    '.app-header-page',
    '.app-status-bar',
    '.status-reachability',
    '.screen-stack',
    '.uic-page-header',
    '.uic-page-header__title',
    '.ds-page-description',
    '.uic-page-header__actions',
    '.ds-tabs',
    '.ds-tabs [role="tablist"]',
    '.ds-tabs [role="tab"]',
    '.gallery-grid',
    '.surface-card',
    '.surface-card h2',
    '.surface-card p',
    '.control-row',
    '.ds-button',
    '.ds-field',
    '.ds-field > span',
    '.ds-field small',
  ];
  const result = await page.evaluate((panelSelectors) => {
    const visible = (element: HTMLElement): boolean => {
      const rect = element.getBoundingClientRect();
      const style = window.getComputedStyle(element);
      return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
    };
    const failures: string[] = [];
    for (const selector of panelSelectors) {
      for (const element of Array.from(document.querySelectorAll<HTMLElement>(selector))) {
        if (!visible(element)) continue;
        const delta = Math.ceil(element.scrollWidth - element.clientWidth);
        if (delta > 1) failures.push(`${selector} overflow=${delta} text=${element.textContent?.trim().slice(0, 80) ?? ''}`);
      }
    }
    return {
      documentOverflow: Math.ceil(document.documentElement.scrollWidth - document.documentElement.clientWidth),
      bodyOverflow: Math.ceil(document.body.scrollWidth - document.body.clientWidth),
      // AppShell (fill mode) clips its own box and main scrolls on its own, so overflow inside either never reaches the document.
      shellOverflow: Math.max(...['.app-shell', '.app-shell [role="main"]'].map((selector) => ((box) => box === null ? 0 : Math.ceil(box.scrollWidth - box.clientWidth))(document.querySelector<HTMLElement>(selector)))),
      failures,
    };
  }, selectors);
  expect(result.documentOverflow, JSON.stringify(result.failures)).toBeLessThanOrEqual(1);
  expect(result.bodyOverflow, JSON.stringify(result.failures)).toBeLessThanOrEqual(1);
  expect(result.shellOverflow, JSON.stringify(result.failures)).toBeLessThanOrEqual(1);
  expect(result.failures).toEqual([]);
}

export async function expectLocatorWithinViewportX(locator: Locator): Promise<void> {
  await locator.scrollIntoViewIfNeeded();
  await expect(locator).toBeVisible();
  const box = await locator.boundingBox();
  expect(box).not.toBeNull();
  if (!box) return;
  const viewport = locator.page().viewportSize();
  expect(viewport).not.toBeNull();
  if (!viewport) return;
  expect(Math.floor(box.x)).toBeGreaterThanOrEqual(0);
  expect(Math.ceil(box.x + box.width)).toBeLessThanOrEqual(viewport.width + 1);
}

export async function expectTextScaleLabelsReachable(page: Page): Promise<void> {
  await expectTextScalePanelsReflow(page);
  const reachable = [
    page.getByRole('tab', { name: /컨트롤/i }),
    page.getByRole('tab', { name: /상태/i }),
    page.getByRole('tab', { name: /데이터 표시/i }),
    page.getByRole('button', { name: /기본/i }),
    page.getByRole('button', { name: /보조/i }),
    page.getByRole('button', { name: /위험/i }),
    page.getByText('저장소 ID', { exact: true }),
    page.getByText('공통 선택 콤보박스', { exact: true }),
    page.getByRole('combobox', { name: /공통 선택 콤보박스/i }),
  ];
  for (const locator of reachable) await expectLocatorWithinViewportX(locator);
}

export async function reportFontDiagnostics(page: Page, label: string): Promise<void> {
  const selectors = ['.brand-mark', '.app-status-bar .status-text', '.uic-page-header__title', '.ds-page-description', '.desktop-sidebar a[aria-current]', '.ds-tabs [role="tab"]', '.ds-button', '.ds-field > span'];
  const client = await page.context().newCDPSession(page);
  try {
    await client.send('DOM.enable');
    await client.send('CSS.enable');
    const { root } = await client.send('DOM.getDocument');
    const diagnostics: Array<{ selector: string; text: string; computed: { fontFamily: string; fontSize: string; fontWeight: string }; platformFonts: unknown[] }> = [];
    for (const selector of selectors) {
      const { nodeId } = await client.send('DOM.querySelector', { nodeId: root.nodeId, selector });
      if (!nodeId) continue;
      const computed = await page.locator(selector).first().evaluate((element) => {
        const style = window.getComputedStyle(element);
        return { fontFamily: style.fontFamily, fontSize: style.fontSize, fontWeight: style.fontWeight };
      });
      const text = await page.locator(selector).first().evaluate((element) => element.textContent?.trim().slice(0, 80) ?? '');
      const { fonts } = await client.send('CSS.getPlatformFontsForNode', { nodeId });
      diagnostics.push({ selector, text, computed, platformFonts: fonts as unknown[] });
    }
    const browser = await page.evaluate(() => ({ userAgent: navigator.userAgent, language: navigator.language, devicePixelRatio: window.devicePixelRatio }));
    console.log(`WEBUI_FONT_DIAGNOSTICS ${JSON.stringify({ label, browser, diagnostics })}`);
  } finally {
    await client.detach();
  }
}
