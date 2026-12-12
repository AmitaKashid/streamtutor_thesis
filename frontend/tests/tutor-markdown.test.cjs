const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

const filename = path.resolve(__dirname, '../app/tutor-markdown.tsx');
const source = fs.readFileSync(filename, 'utf8');
const output = ts.transpileModule(source, { compilerOptions: {
  jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020,
}}).outputText;
const compiled = new Module(filename, module);
compiled.filename = filename;
compiled.paths = Module._nodeModulePaths(path.dirname(filename));
compiled._compile(output, filename);
const { TutorMarkdown } = compiled.exports;
const render = (text) => renderToStaticMarkup(React.createElement(TutorMarkdown, { text }));

test('renders headings, emphasis and lists while escaping HTML', () => {
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, {
    text: '### Overview\nA **decision tree** predicts a class.\n- First step\n<script>alert(1)</script>',
  }));
  assert.match(html, /role="heading"[^>]*>Overview/);
  assert.match(html, /<strong>decision tree<\/strong>/);
  assert.match(html, /First step/);
  assert.match(html, /<ul[^>]*><li>First step<\/li><\/ul>/);
  assert.ok(!html.includes('###'));
  assert.ok(!html.includes('**'));
  assert.ok(html.includes('&lt;script&gt;'));
  assert.ok(!html.includes('<script>'));
});

test('preserves ordered and unordered list structure as streamed text grows', () => {
  const partial = render('1. First step\n2. Sec');
  assert.match(partial, /<ol[^>]*><li value="1">First step<\/li><li value="2">Sec<\/li><\/ol>/);
  const complete = render('1. First step\n2. Second step\n\n- A **key** point');
  assert.match(complete, /<li value="2">Second step<\/li>/);
  assert.match(complete, /<ul[^>]*><li>A <strong>key<\/strong> point<\/li><\/ul>/);
});

test('renders inline arrows, fractions, subscripts and Greek symbols as accessible math', () => {
  const html = render(String.raw`The branch $\rightarrow$ a leaf, \(x_1 \leq 3\), and $\frac{1}{2} \alpha$.`);
  assert.match(html, /<mo>→<\/mo>/);
  assert.match(html, /<msub>/);
  assert.match(html, /<mo>≤<\/mo>/);
  assert.match(html, /<mfrac>/);
  assert.match(html, /<mi>α<\/mi>/);
  assert.match(html, /class="katex-mathml"/);
  assert.match(html, /class="katex-html" aria-hidden="true"/);
});

test('renders single-line and multiline display equations without dropping surrounding text', () => {
  for (const text of [
    String.raw`Before
$$
H(X) = -\sum_i p_i \log p_i
$$
After`,
    String.raw`Before
\[ H(X) =
\frac{1}{2} \]
After`,
    String.raw`Before
$$x^2 + 1$$
After`,
  ]) {
    const html = render(text);
    assert.match(html, /Before/);
    assert.match(html, /After/);
    assert.match(html, /class="katex-display"/);
  }
});

test('renders math in emphasized text and lists, plus common bare symbol commands', () => {
  const html = render(String.raw`**Result: $x_1$**
- Threshold \(x \geq 2\)
A \rightarrow B and x \neq y.`);
  assert.match(html, /<strong>Result: <span/);
  assert.match(html, /<li>Threshold .*<mo>≥<\/mo>/);
  assert.match(html, /A → B and x ≠ y/);
});

test('displays common named and numeric HTML symbol entities without interpreting markup', () => {
  const html = render('A &rarr; B; x &le; 3; &#8594; and &#x2265;. &lt;script&gt;hi&lt;/script&gt;. `&rarr;`');
  assert.match(html, /A → B; x ≤ 3; → and ≥\./);
  assert.match(html, /&lt;script&gt;hi&lt;\/script&gt;/);
  assert.match(html, /<code[^>]*>&amp;rarr;<\/code>/);
  assert.doesNotMatch(html, /<script>/);
});

test('keeps prices and code literal without interpreting their dollar signs or backslashes', () => {
  const html = render('Costs $5 and $10. Escaped: \\$20. `$\\rightarrow$`\n\n```python\nprice = \"$5 and $10\"\nsymbol = \"\\\\rightarrow\"\n```');
  assert.match(html, /Costs \$5 and \$10\. Escaped: \$20/);
  assert.match(html, /<code[^>]*>\$\\rightarrow\$<\/code>/);
  assert.match(html, /<pre[^>]*><code>price = &quot;\$5 and \$10&quot;/);
  assert.match(html, /symbol = &quot;\\\\rightarrow&quot;/);
  assert.doesNotMatch(html, /class="katex"/);
});

test('preserves incomplete, malformed and unsupported formulas instead of losing content', () => {
  const partial = render(String.raw`A formula: $\frac{1}{`);
  assert.match(partial, /\$\\frac\{1\}\{/);
  assert.doesNotMatch(partial, /class="katex"/);
  const completed = render(String.raw`A formula: $\frac{1}{2}$`);
  assert.match(completed, /<mfrac>/);
  const incompleteBlock = render(String.raw`$$x^2$`);
  assert.match(incompleteBlock, /\$\$x\^2\$/);
  assert.doesNotMatch(incompleteBlock, /class="katex"/);
  const invalid = render(String.raw`Unknown $\notacommand{x}$`);
  assert.match(invalid, /\$\\notacommand\{x\}\$/);
});

test('does not execute model-provided HTML or trusted TeX commands', () => {
  const html = render(String.raw`$\href{javascript:alert(1)}{link}$ <script>alert(1)</script>`);
  assert.doesNotMatch(html, /<script>|href="javascript:/);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
  assert.match(html, /\$\\href\{javascript:alert\(1\)\}\{link\}\$/);
});
