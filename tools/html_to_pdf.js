// node tools/html_to_pdf.js in.html out.pdf   (uses Playwright's Chromium)
// Page size, margins, border and page numbers come from the @page rules in the HTML.
const { chromium } = require('playwright');
(async () => {
  const [inp, out] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + require('path').resolve(inp), { waitUntil: 'networkidle' });
  await p.pdf({ path: out, preferCSSPageSize: true, printBackground: true });
  await b.close();
})();
