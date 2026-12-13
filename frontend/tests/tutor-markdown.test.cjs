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

test('renders a small written decision tree with accessible labels and branches', () => {
  const text = 'A simple example:\n```mermaid\nflowchart TD\nA{"Rain?"} -->|Yes| B["Take umbrella"]\nA -->|No| C["Leave umbrella"]\n```\nThe labels show the paths.';
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text, allowDiagrams: true }));
  assert.match(html, /<svg[^>]*role="img"/);
  assert.match(html, /<title[^>]*>Explanation diagram<\/title>/);
  assert.match(html, /Rain\?, Yes, leads to Take umbrella/);
  assert.match(html, /Diagram as text/);
  assert.match(html, /The labels show the paths/);
  assert.doesNotMatch(html, /```mermaid/);
});

test('keeps short sequences at a compact intrinsic size', () => {
  const source = 'flowchart TD\nA["Learn probabilities"] --> B["Classify a new item"]';
  const diagram = compiled.exports.parseTutorFlowchart(source);
  assert.equal(diagram.layout, 'horizontal');
  assert.deepEqual([diagram.width, diagram.height], [460, 80]);
  assert.equal(diagram.nodes[0].y, diagram.nodes[1].y);
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, {
    text: `\`\`\`mermaid\n${source}\n\`\`\``, allowDiagrams: true,
  }));
  const svg = html.match(/<svg\b[^>]*>/)[0];
  assert.match(svg, /width="460" height="80"/);
  assert.doesNotMatch(svg, /width:100%|min-width/);
  assert.match(html, /overflow-x-auto/);
  assert.match(html, /Learn probabilities leads to Classify a new item/);
});

test('keeps branches and labeled paths readable without stretching wide graphs', () => {
  const source = [
    'flowchart TD',
    'A{"A question?"} -->|Yes| B["First path"]',
    'A -->|No| C["Second path"]',
    'B --> D["First outcome"]',
    'B --> E["Second outcome"]',
    'C --> F["Third outcome"]',
    'C --> G["Fourth outcome"]',
  ].join('\n');
  const diagram = compiled.exports.parseTutorFlowchart(source);
  assert.equal(diagram.layout, 'vertical');
  assert.deepEqual([diagram.width, diagram.height], [900, 344]);
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, {
    text: `\`\`\`mermaid\n${source}\n\`\`\``, allowDiagrams: true,
  }));
  const svg = html.match(/<svg\b[^>]*>/)[0];
  assert.match(svg, /width="900" height="344"/);
  assert.match(html, /w-fit max-w-full/);
  assert.match(html, /overflow-x-auto/);
  assert.match(html, /A question\?, Yes, leads to First path/);
  assert.doesNotMatch(svg, /width:100%|min-width/);
});

test('plots the actual supplied pairs as a compact, accessible scatter plot', () => {
  const chart = { type: 'scatter', title: 'Study time and score', x: 'Hours', y: 'Score', data: [[1,50],[2,60],[3,70]] };
  const text = `Here are three hypothetical points.\n\`\`\`tutor-chart\n${JSON.stringify(chart)}\n\`\`\``;
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text, allowDiagrams: true }));
  assert.match(html, /Study time and score/);
  assert.match(html, /Illustrative chart/);
  assert.match(html, /Hours versus Score\. Pairs: 1: 50; 2: 60; 3: 70/);
  assert.match(html, /<circle[^>]*cx="88" cy="188"/);
  assert.match(html, /<circle[^>]*cx="250" cy="113"/);
  assert.match(html, /<circle[^>]*cx="412" cy="38"/);
  assert.equal((html.match(/<circle\b/g) || []).length, 3);
  assert.match(html, /Chart values/);
  assert.match(html, /width="460" height="260"/);
  assert.match(html, /overflow-x-auto/);
  assert.doesNotMatch(html, /<polyline|NaN|Infinity|<script>/);
  assert.equal(compiled.exports.diagramsPresented(text, true), true);
  assert.equal(compiled.exports.diagramsPresented(text, false), false);
});

test('compares categories with an accurate zero baseline, including negative values', () => {
  const chart = { type: 'bar', title: 'Change by group', x: 'Group', y: 'Change', data: [['A',-2],['B',3],['C',0]] };
  const text = `\`\`\`tutor-chart\n${JSON.stringify(chart)}\n\`\`\``;
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text, allowDiagrams: true }));
  assert.match(html, /Change by Group\. Values: A: -2; B: 3; C: 0/);
  assert.match(html, /<rect x="154" y="31" width="104"/);
  assert.match(html, /<rect x="258" y="62" width="156"/);
  assert.doesNotMatch(html, /NaN|Infinity/);
});

test('validates chart data and keeps untrusted labels as text', () => {
  const base = { type: 'scatter', title: '<script>bad</script>', x: 'X', y: 'Y', data: [[1,2],[3,4]] };
  const parse = compiled.exports.parseTutorChart;
  assert.ok(parse(JSON.stringify(base)));
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, {
    text: `\`\`\`tutor-chart\n${JSON.stringify(base)}\n\`\`\``, allowDiagrams: true,
  }));
  assert.match(html, /&lt;script&gt;bad&lt;\/script&gt;/);
  assert.doesNotMatch(html, /<script>/);
  for (const bad of [
    { ...base, data: [[1,2]] },
    { ...base, data: [[1,'2'],[3,4]] },
    { ...base, data: [[1,2],[1e20,4]] },
    { ...base, type: 'line' },
    { ...base, type: 'bar', data: [['A',1],['A',2]] },
    { ...base, title: '' },
  ]) assert.equal(parse(JSON.stringify(bad)), null);
  assert.equal(parse('{"type":"scatter","data":[[1,2],[1e999,3]]}'), null);
  assert.equal(parse('x'.repeat(4097)), null);
  assert.equal(parse(JSON.stringify({ ...base, data: [[1,2],[1 + Number.EPSILON,3]] })), null);
});

test('hides charts in spoken turns and rejects invalid or incomplete delivery', () => {
  const chart = '{"type":"scatter","title":"Trend","x":"Hours","y":"Score","data":[[1,50],[2,60]]}';
  const valid = `Before\n\`\`\`tutor-chart\n${chart}\n\`\`\`\nAfter`;
  const hidden = renderToStaticMarkup(React.createElement(TutorMarkdown, { text: valid, allowDiagrams: false }));
  assert.match(hidden, /Before/);
  assert.match(hidden, /After/);
  assert.doesNotMatch(hidden, /<svg|tutor-chart|Score/);
  const partial = valid.replace('```\nAfter', '');
  const pending = renderToStaticMarkup(React.createElement(TutorMarkdown, { text: partial, allowDiagrams: true, streaming: true }));
  assert.match(pending, /Preparing diagram/);
  assert.doesNotMatch(pending, /Hours|Score/);
  assert.equal(compiled.exports.diagramsPresented(partial, true), false);
  assert.equal(compiled.exports.diagramsPresented(valid.replace(chart, '{}'), true), false);
});

test('suppresses diagrams in speech mode and does not expose their source', () => {
  const text = 'Before\n```mermaid\nflowchart TD\nA["Secret node"] --> B["Outcome"]\n```\nAfter';
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text, allowDiagrams: false }));
  assert.match(html, /Before/);
  assert.match(html, /After/);
  assert.doesNotMatch(html, /<svg|Secret node|flowchart TD/);
});

test('waits for a streaming fence, then renders and handles malformed diagrams safely', () => {
  const partial = 'Intro\n```mermaid\nflowchart TD\nA["Rain?"] -->';
  const streaming = renderToStaticMarkup(React.createElement(TutorMarkdown, { text: partial, allowDiagrams: true, streaming: true }));
  assert.match(streaming, /Preparing diagram/);
  assert.doesNotMatch(streaming, /flowchart TD/);
  const ended = renderToStaticMarkup(React.createElement(TutorMarkdown, { text: partial, allowDiagrams: true, streaming: false }));
  assert.match(ended, /Diagram could not be displayed/);
  const invalid = 'Before\n```mermaid\nflowchart TD\nA["X"] --> B["Y"]\nclick A "javascript:alert(1)"\n```\nAfter';
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text: invalid, allowDiagrams: true }));
  assert.match(html, /Diagram could not be displayed/);
  assert.match(html, /After/);
  assert.doesNotMatch(html, /<svg|href="javascript:/);
});

test('renders untrusted labels as escaped text and rejects cycles and excessive graphs', () => {
  const safe = '```mermaid\nflowchart TD\nA["<script>alert(1)</script>"] --> B["Safe"]\n```';
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text: safe, allowDiagrams: true }));
  assert.match(html, /<svg/);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
  assert.doesNotMatch(html, /<script>/);
  const cyclic = '```mermaid\nflowchart TD\nA["First"] --> B["Second"]\nB --> A\n```';
  assert.match(renderToStaticMarkup(React.createElement(TutorMarkdown, { text: cyclic, allowDiagrams: true })), /Diagram could not be displayed/);
});

test('accepts ordinary unquoted Mermaid labels as well as quoted labels', () => {
  const text = '```mermaid\nflowchart TD\nA{Rain?} -->|Yes| B[Take umbrella]\nA -->|No| C[Stay dry]\n```';
  const html = renderToStaticMarkup(React.createElement(TutorMarkdown, { text, allowDiagrams: true }));
  assert.match(html, /<svg/);
  assert.match(html, /Take umbrella/);
});

test('delivery acknowledgement rejects hidden, invalid or unfinished diagrams', () => {
  const { diagramsPresented } = compiled.exports;
  const valid = 'Text\n```mermaid\nflowchart TD\nA["Question"] --> B["Outcome"]\n```';
  assert.equal(diagramsPresented(valid, true), true);
  assert.equal(diagramsPresented(valid, false), false);
  assert.equal(diagramsPresented(valid.replace('flowchart TD', 'flowchart LR'), true), false);
  assert.equal(diagramsPresented(valid.slice(0, -3), true), false);
  assert.equal(diagramsPresented('No diagram here.', false), true);
  assert.equal(diagramsPresented('```python\nprint(1)\n```', false), true);
});

test('rejects oversized or unsupported diagram programs without executing them', () => {
  const longChain = ['flowchart TD'];
  for (let i = 0; i < 10; i++) longChain.push(`N${i}["Node ${i}"] --> N${i+1}["Node ${i+1}"]`);
  const { parseTutorFlowchart } = compiled.exports;
  assert.equal(parseTutorFlowchart(longChain.join('\n')), null);
  assert.equal(parseTutorFlowchart('flowchart TD\nA["A"] --> B["B"]\nclick A "https://example.com"'), null);
  assert.equal(parseTutorFlowchart('flowchart TD\nA["A"] --> B["B"]\nB --> A'), null);
});
