import { memo, useId, type ReactNode } from "react";
import { renderToString } from "katex";

// Keep generated text as data. Only KaTeX's output, produced with untrusted
// input protections, is inserted as HTML; everything else is escaped by React.
const MAX_MATH_CHARS = 4096;
const UNSAFE_TEX_COMMAND = /\\(?:href|url|includegraphics|htmlClass|htmlId|htmlStyle|htmlData)\b/;
const SYMBOLS: Record<string, string> = {
  rightarrow: "→", to: "→", leftarrow: "←", leftrightarrow: "↔",
  Rightarrow: "⇒", implies: "⇒", iff: "⇔", le: "≤", leq: "≤",
  ge: "≥", geq: "≥", ne: "≠", neq: "≠", approx: "≈",
  times: "×", cdot: "·", div: "÷", pm: "±", infty: "∞",
  in: "∈", notin: "∉", subseteq: "⊆", sum: "∑",
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε",
  theta: "θ", lambda: "λ", mu: "μ", pi: "π", sigma: "σ", Delta: "Δ",
};
const ENTITIES: Record<string, string> = {
  amp: "&", lt: "<", gt: ">", rarr: "→", larr: "←", harr: "↔",
  rArr: "⇒", hArr: "⇔", le: "≤", ge: "≥", ne: "≠", asymp: "≈",
  times: "×", divide: "÷", plusmn: "±", infin: "∞", isin: "∈",
  notin: "∉", sum: "∑", alpha: "α", beta: "β", gamma: "γ",
  delta: "δ", theta: "θ", lambda: "λ", mu: "μ", pi: "π", sigma: "σ",
};
const ENTITY_SYMBOLS = new Set(Object.values(ENTITIES));

const MathExpression = memo(function MathExpression({ tex, source, display }: {
  tex: string; source: string; display: boolean;
}) {
  if (!tex.trim() || tex.length > MAX_MATH_CHARS || UNSAFE_TEX_COMMAND.test(tex)) return <>{source}</>;
  let html: string;
  try {
    html = renderToString(tex, {
      displayMode: display,
      output: "htmlAndMathml",
      throwOnError: true,
      trust: false,
      maxExpand: 100,
      maxSize: 10,
      strict: "ignore",
      macros: {},
    });
  } catch {
    // Preserve malformed or unsupported expressions as escaped text below.
    html = "";
  }
  if (!html) return <>{source}</>;
  return <span className={display ? "math-display" : undefined} dangerouslySetInnerHTML={{ __html: html }} />;
});

function isEscaped(text: string, index: number): boolean {
  let count = 0;
  for (let i = index - 1; i >= 0 && text[i] === "\\"; i--) count++;
  return count % 2 === 1;
}

function findClosing(text: string, delimiter: string, from: number): number {
  let pos = from;
  while (pos < text.length) {
    // Dollar signs inside inline code are not closing math delimiters.
    if (text[pos] === "`" && !isEscaped(text, pos)) {
      const endCode = text.indexOf("`", pos + 1);
      if (endCode !== -1) { pos = endCode + 1; continue; }
    }
    if (text.startsWith(delimiter, pos) && !isEscaped(text, pos)) {
      if (delimiter === "$") {
        // Avoid interpreting common prices such as "$5 and $10" as math.
        if (text[pos + 1] === "$" || text[pos - 1] === "$") { pos++; continue; }
        if (/\s/.test(text[pos - 1] || "") || /\d/.test(text[pos + 1] || "")) return -1;
      }
      return pos;
    }
    pos++;
  }
  return -1;
}

// Inline code and emphasis are parsed before their contents, so TeX works
// inside bold text but literal code never turns into formatted mathematics.
function inline(text: string, depth = 0): ReactNode[] {
  const nodes: ReactNode[] = [];
  let buffer = "";
  const flush = () => { if (buffer) { nodes.push(buffer); buffer = ""; } };

  for (let i = 0; i < text.length;) {
    const escaped = isEscaped(text, i);
    if (text[i] === "\\" && text[i + 1] === "$" && !escaped) {
      buffer += "$"; i += 2; continue;
    }
    if (text[i] === "`" && !escaped) {
      const end = text.indexOf("`", i + 1);
      if (end > i + 1) {
        flush();
        nodes.push(<code key={i} className="rounded bg-slate-100 px-1">{text.slice(i + 1, end)}</code>);
        i = end + 1; continue;
      }
    }
    if (depth < 8 && !escaped) {
      const marker = text.startsWith("**", i) ? "**" : text.startsWith("__", i) ? "__" : text[i] === "*" ? "*" : "";
      if (marker) {
        const end = text.indexOf(marker, i + marker.length);
        if (end > i + marker.length) {
          flush();
          const contents = inline(text.slice(i + marker.length, end), depth + 1);
          nodes.push(marker === "*" ? <em key={i}>{contents}</em> : <strong key={i}>{contents}</strong>);
          i = end + marker.length; continue;
        }
      }
    }

    let opening = "";
    let closing = "";
    let display = false;
    if (!escaped && text.startsWith("$$", i)) { opening = closing = "$$"; display = true; }
    else if (!escaped && text.startsWith("\\(", i)) { opening = "\\("; closing = "\\)"; }
    else if (!escaped && text.startsWith("\\[", i)) { opening = "\\["; closing = "\\]"; display = true; }
    else if (!escaped && text[i] === "$" && text[i + 1] && !/\s/.test(text[i + 1])) {
      opening = closing = "$";
    }
    if (opening) {
      const end = findClosing(text, closing, i + opening.length);
      if (end > i + opening.length) {
        const after = end + closing.length;
        flush();
        nodes.push(<MathExpression key={i} tex={text.slice(i + opening.length, end)}
          source={text.slice(i, after)} display={display} />);
        i = after; continue;
      }
      if (opening !== "$") {
        // The stream may complete this expression on a later update.
        buffer += text.slice(i); break;
      }
    }

    // Models also sometimes emit a common TeX symbol without math delimiters.
    if (!escaped && text[i] === "\\") {
      const command = text.slice(i).match(/^\\([A-Za-z]+)(?![A-Za-z])/);
      const symbol = command && SYMBOLS[command[1]];
      if (symbol) { buffer += symbol; i += command![0].length; continue; }
    }
    if (text[i] === "&") {
      const entity = text.slice(i).match(/^&([A-Za-z]+|#(?:x[0-9a-fA-F]+|[0-9]+));/);
      if (entity) {
        let symbol = ENTITIES[entity[1]];
        if (entity[1].startsWith("#")) {
          const value = entity[1].slice(1);
          const code = value[0]?.toLowerCase() === "x"
            ? Number.parseInt(value.slice(1), 16) : Number.parseInt(value, 10);
          if (Number.isInteger(code) && code >= 0 && code <= 0x10ffff) {
            const candidate = String.fromCodePoint(code);
            if (ENTITY_SYMBOLS.has(candidate)) symbol = candidate;
          }
        }
        if (symbol) { buffer += symbol; i += entity[0].length; continue; }
      }
    }
    buffer += text[i];
    i++;
  }
  flush();
  return nodes;
}

// A deliberately small flowchart subset. Model output is untrusted data: it is
// parsed into bounded records and rendered by React, never inserted as HTML.
type DiagramNode = { id: string; label: string; shape: "box" | "decision" | "round"; level: number; x: number; y: number };
type DiagramEdge = { from: string; to: string; label: string };
type Diagram = { nodes: DiagramNode[]; edges: DiagramEdge[]; width: number; height: number; layout: "horizontal" | "vertical" };
const MAX_DIAGRAM_CHARS = 4096;

export function parseTutorFlowchart(source: string): Diagram | null {
  if (!source || source.length > MAX_DIAGRAM_CHARS) return null;
  const lines = source.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  if (lines.length < 2 || lines.length > 30 || !/^(?:flowchart|graph)\s+(?:TD|TB)\s*;?$/i.test(lines[0])) return null;
  const nodes = new Map<string, { id: string; label: string | null; shape: DiagramNode["shape"] }>();
  const edges: DiagramEdge[] = [];
  const parseNode = (input: string) => {
    const match = input.trim().match(/^([A-Za-z][A-Za-z0-9_]{0,15})(?:\s*(?:\[([^\]\n]{1,74})\]|\{([^}\n]{1,74})\}|\(([^)\n]{1,74})\)))?$/);
    if (!match) return null;
    const raw = (match[2] || match[3] || match[4] || "").trim();
    // Quoted and ordinary unquoted Mermaid labels are text, never markup.
    const label = raw.startsWith('"') && raw.endsWith('"') ? raw.slice(1, -1).trim() : raw;
    const shape: DiagramNode["shape"] = match[3] ? "decision" : match[4] ? "round" : "box";
    if (raw && (!label || label.length > 72 || label.includes('"') || /[\u0000-\u001f]/.test(label))) return null;
    const old = nodes.get(match[1]);
    if (old && label && old.label && (old.label !== label || old.shape !== shape)) return null;
    nodes.set(match[1], { id: match[1], label: label || old?.label || null, shape: label ? shape : (old?.shape || "box") });
    return match[1];
  };
  for (const raw of lines.slice(1)) {
    const line = raw.replace(/;\s*$/, "");
    const arrow = line.match(/^(.*?)\s*-->\s*(?:\|([^|\n]{1,30})\|\s*)?(.+?)\s*$/);
    if (!arrow) {
      if (!parseNode(line)) return null;
      continue;
    }
    const from = parseNode(arrow[1]);
    const to = parseNode(arrow[3]);
    const label = (arrow[2] || "").trim();
    if (!from || !to || from === to || /[\u0000-\u001f]/.test(label) ||
        edges.some((e) => e.from === from && e.to === to)) return null;
    edges.push({ from, to, label });
  }
  if (nodes.size < 2 || nodes.size > 10 || edges.length < 1 || edges.length > 12 ||
      [...nodes.values()].some((node) => !node.label)) return null;
  const incoming = new Map([...nodes.keys()].map((id) => [id, 0]));
  const outgoing = new Map([...nodes.keys()].map((id) => [id, [] as string[]]));
  for (const edge of edges) {
    incoming.set(edge.to, incoming.get(edge.to)! + 1);
    outgoing.get(edge.from)!.push(edge.to);
  }
  if ([...outgoing.values()].some((targets) => targets.length > 3)) return null;
  const roots = [...nodes.keys()].filter((id) => incoming.get(id) === 0);
  if (roots.length !== 1) return null;
  const queue = [...roots];
  const level = new Map<string, number>([[roots[0], 0]]);
  const order: string[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    order.push(id);
    for (const next of outgoing.get(id)!) {
      level.set(next, Math.max(level.get(next) || 0, level.get(id)! + 1));
      incoming.set(next, incoming.get(next)! - 1);
      if (incoming.get(next) === 0) queue.push(next);
    }
  }
  if (order.length !== nodes.size || edges.some((edge) => level.get(edge.to)! !== level.get(edge.from)! + 1)) return null;
  const rows: string[][] = [];
  for (const id of order) (rows[level.get(id)!] ||= []).push(id);
  if (rows.length > 6 || rows.some((row) => row.length > 4)) return null;
  // Avoid drawing crossing lines when the compact layout cannot represent a
  // graph clearly. The explanation and source remain available instead.
  for (let i = 0; i < edges.length; i++) for (let j = i + 1; j < edges.length; j++) {
    const a = edges[i], b = edges[j];
    if (level.get(a.from) !== level.get(b.from) || a.from === b.from || a.to === b.to) continue;
    const sourceRow = rows[level.get(a.from)!], targetRow = rows[level.get(a.to)!];
    if ((sourceRow.indexOf(a.from) - sourceRow.indexOf(b.from)) * (targetRow.indexOf(a.to) - targetRow.indexOf(b.to)) < 0) return null;
  }
  const columns = Math.max(...rows.map((row) => row.length));
  // An unlabeled short chain is easier to scan from left to right. Branches,
  // labeled edges and longer sequences retain the tree layout.
  const horizontal = rows.length <= 3 && rows.every((row) => row.length === 1) &&
    edges.every((edge) => !edge.label);
  const width = horizontal ? rows.length * 220 + 20 : Math.max(220, columns * 220 + 20);
  const positioned: DiagramNode[] = [];
  for (const [depth, row] of rows.entries()) for (const [column, id] of row.entries()) {
    const node = nodes.get(id)!;
    positioned.push({ id, label: node.label!, shape: node.shape, level: depth,
      x: horizontal ? 120 + depth * 220 : (width - row.length * 220) / 2 + column * 220 + 110,
      y: horizontal ? 40 : 40 + depth * 132 });
  }
  return { nodes: positioned, edges, width,
    height: horizontal ? 80 : 80 + (rows.length - 1) * 132,
    layout: horizontal ? "horizontal" : "vertical" };
}

type ScatterChart = { type: "scatter"; title: string; x: string; y: string; data: [number, number][] };
type BarChart = { type: "bar"; title: string; x: string; y: string; data: [string, number][] };
type TutorChart = ScatterChart | BarChart;

// Model output is data, never JavaScript, HTML, or a chart configuration API.
// Bounds keep rendering predictable and invalid specifications fail closed.
export function parseTutorChart(source: string): TutorChart | null {
  if (!source || source.length > MAX_DIAGRAM_CHARS) return null;
  let chart: unknown;
  try { chart = JSON.parse(source); } catch { return null; }
  if (!chart || typeof chart !== "object" || Array.isArray(chart)) return null;
  const value = chart as Record<string, unknown>;
  const label = (v: unknown, limit: number): v is string => typeof v === "string" &&
    v.trim().length > 0 && v.length <= limit && !/[\u0000-\u001f\u007f]/.test(v);
  const number = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v) && Math.abs(v) <= 1e9;
  if (!label(value.title, 64) || !label(value.x, 24) || !label(value.y, 24) ||
      !Array.isArray(value.data) || value.data.length < 2 || value.data.length > 10) return null;
  if (value.type === "scatter" && value.data.every((row) => Array.isArray(row) && row.length === 2 && number(row[0]) && number(row[1]))) {
    const data = value.data as [number, number][];
    if (!chartTicks(...chartDomain(data.map(([x]) => x))) || !chartTicks(...chartDomain(data.map(([, y]) => y)))) return null;
    return { type: "scatter", title: value.title, x: value.x, y: value.y, data };
  }
  if (value.type === "bar" && value.data.length <= 8 &&
      value.data.every((row) => Array.isArray(row) && row.length === 2 && label(row[0], 18) && number(row[1])) &&
      new Set(value.data.map((row) => row[0].trim().toLowerCase())).size === value.data.length) {
    const data = value.data as [string, number][];
    if (!chartTicks(...chartDomain(data.map(([, y]) => y), true))) return null;
    return { type: "bar", title: value.title, x: value.x, y: value.y, data };
  }
  return null;
}

// A delivery acknowledgement must not claim a hidden, invalid, or incomplete
// diagram was presented. Ordinary code blocks are outside this check.
export function diagramsPresented(text: string, allowDiagrams: boolean): boolean {
  const lines = text.split("\n");
  for (let index = 0; index < lines.length; index++) {
    const fence = lines[index].match(/^\s*(`{3,}|~{3,})/);
    if (!fence) continue;
    const language = lines[index].slice(lines[index].indexOf(fence[1]) + fence[1].length).trim().toLowerCase().split(/\s+/, 1)[0];
    const marker = fence[1][0], minimum = fence[1].length;
    const content: string[] = [];
    while (++index < lines.length) {
      const closing = lines[index].trim();
      if (closing.length >= minimum && [...closing].every((c) => c === marker)) break;
      content.push(lines[index]);
    }
    if ((language === "mermaid" || language === "tutor-chart") &&
        (!allowDiagrams || index >= lines.length ||
         !(language === "mermaid" ? parseTutorFlowchart(content.join("\n")) : parseTutorChart(content.join("\n"))))) return false;
  }
  return true;
}

function diagramLines(label: string): string[] {
  const result: string[] = [];
  for (const word of label.split(/\s+/)) {
    const pieces = word.match(/.{1,22}/gu) || [];
    for (const piece of pieces) {
      const last = result.length - 1;
      if (last >= 0 && result[last].length + 1 + piece.length <= 22) result[last] += " " + piece;
      else result.push(piece);
    }
  }
  return result;
}

function TutorDiagram({ diagram }: { diagram: Diagram }) {
  const id = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const byId = new Map(diagram.nodes.map((node) => [node.id, node]));
  const description = diagram.edges.map((edge) => {
    const from = byId.get(edge.from)!.label, to = byId.get(edge.to)!.label;
    return `${from}${edge.label ? `, ${edge.label},` : ""} leads to ${to}.`;
  });
  return <figure className="my-4 w-fit max-w-full rounded-xl border border-blue-100 bg-blue-50/40 p-3">
    <div className="overflow-x-auto" tabIndex={0} aria-label="Scrollable diagram">
      <svg role="img" aria-labelledby={`${id}-title ${id}-desc`} viewBox={`0 0 ${diagram.width} ${diagram.height}`}
        width={diagram.width} height={diagram.height} style={{ display: "block", maxWidth: "none", marginInline: "auto" }}>
        <title id={`${id}-title`}>Explanation diagram</title>
        <desc id={`${id}-desc`}>{description.join(" ")}</desc>
        <defs><marker id={`${id}-arrow`} markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L8,4 L0,8 Z" fill="#64748b" /></marker></defs>
        {diagram.edges.map((edge, index) => {
          const from = byId.get(edge.from)!, to = byId.get(edge.to)!;
          const y1 = from.y + 34, y2 = to.y - 38, mid = (y1 + y2) / 2;
          const x = (from.x + to.x) / 2;
          const radius = (node: DiagramNode) => node.shape === "decision" && diagramLines(node.label).length <= 2 ? 94 : 86;
          const path = diagram.layout === "horizontal"
            ? `M ${from.x + radius(from)} ${from.y} L ${to.x - radius(to) - 4} ${to.y}`
            : `M ${from.x} ${y1} C ${from.x} ${mid}, ${to.x} ${mid}, ${to.x} ${y2}`;
          return <g key={`edge-${index}`}>
            <path d={path} fill="none" stroke="#64748b" strokeWidth="1.7" markerEnd={`url(#${id}-arrow)`} />
            {edge.label ? <g><rect x={x - Math.min(edge.label.length * 3.6 + 7, 114)} y={mid - 11} width={Math.min(edge.label.length * 7.2 + 14, 228)} height="22" rx="8" fill="#f8fbff" />
              <text x={x} y={mid + 4} textAnchor="middle" fontSize="12" fill="#334155">{edge.label}</text></g> : null}
          </g>;
        })}
        {diagram.nodes.map((node) => {
          const lines = diagramLines(node.label);
          const lineHeight = lines.length > 4 ? 11 : 14;
          return <g key={node.id}>
            {node.shape === "decision" && lines.length <= 2 ? <path d={`M ${node.x} ${node.y-34} L ${node.x+94} ${node.y} L ${node.x} ${node.y+34} L ${node.x-94} ${node.y} Z`} fill="#eff6ff" stroke="#2563eb" strokeWidth="1.5" />
              : <rect x={node.x-86} y={node.y-34} width="172" height="68" rx={node.shape === "round" ? "30" : "12"} fill="#fff" stroke="#2563eb" strokeWidth="1.5" />}
            <text x={node.x} y={node.y - (lines.length - 1) * lineHeight / 2 + 4} textAnchor="middle" fontSize={lines.length > 4 ? 10 : 12} fill="#0f172a">
              {lines.map((line, index) => <tspan key={index} x={node.x} dy={index ? lineHeight : 0}>{line}</tspan>)}
            </text>
          </g>;
        })}
      </svg>
    </div>
    <figcaption className="mt-2 text-xs font-medium text-slate-600">Explanation diagram</figcaption>
    <details className="mt-1 text-xs text-slate-600"><summary className="cursor-pointer">Diagram as text</summary>
      <ul className="mt-2 list-disc pl-5">{description.map((item, index) => <li key={index}>{item}</li>)}</ul>
    </details>
  </figure>;
}

// Keep constant-valued series drawable; preserve the original values in the
// accompanying textual list rather than claiming a fitted trend or statistic.
function chartDomain(values: number[], includeZero = false): [number, number] {
  const min = Math.min(...values, ...(includeZero ? [0] : []));
  const max = Math.max(...values, ...(includeZero ? [0] : []));
  if (min === max) { const pad = Math.abs(min) * 0.1 || 1; return [min - pad, max + pad]; }
  return [min, max];
}

// Pick enough precision to keep tick labels distinct. Extremely narrow or
// unwieldy domains fall back to prose instead of showing ambiguous scales.
function chartTicks(min: number, max: number): string[] | null {
  const values = [min, min + (max-min)/2, max];
  if (values.some((n) => !Number.isFinite(n))) return null;
  for (let precision = 3; precision <= 10; precision++) {
    const labels = values.map((n) => {
      if (n === 0) return "0";
      if (Math.abs(n) >= 10000 || Math.abs(n) < 0.01) {
        const [mantissa, exponent] = n.toExponential(precision - 1).split("e");
        return `${Number(mantissa)}e${Number(exponent)}`;
      }
      return Number(n.toPrecision(precision)).toString();
    });
    // Rounding must not move a tick substantially relative to the axis span.
    const tolerance = (max-min) * 0.005;
    if (new Set(labels).size === 3 && labels.every((label, i) =>
      label.length <= 12 && Math.abs(Number(label) - values[i]) <= tolerance)) return labels;
  }
  return null;
}

function TutorChartGraphic({ chart }: { chart: TutorChart }) {
  const id = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const pairs = chart.data.map(([a, b]) => `${a}: ${b}`);
  const description = chart.type === "scatter"
    ? `${chart.title}. ${chart.x} versus ${chart.y}. Pairs: ${pairs.join("; ")}.`
    : `${chart.title}. ${chart.y} by ${chart.x}. Values: ${pairs.join("; ")}.`;
  const width = 460;
  const height = chart.type === "scatter" ? 260 : 94 + chart.data.length * 31;
  return <figure className="my-4 w-fit max-w-full rounded-xl border border-blue-100 bg-blue-50/40 p-3">
    <figcaption className="mb-1 text-sm font-medium text-slate-800">{chart.title}</figcaption>
    <p className="mb-1 text-xs text-slate-600">Illustrative chart</p>
    <div className="overflow-x-auto" tabIndex={0} aria-label="Scrollable chart">
      <svg role="img" aria-labelledby={`${id}-title ${id}-desc`} viewBox={`0 0 ${width} ${height}`}
        width={width} height={height} style={{ display: "block", maxWidth: "none", marginInline: "auto" }}>
        <title id={`${id}-title`}>{chart.title}</title>
        <desc id={`${id}-desc`}>{description}</desc>
        {chart.type === "scatter" ? (() => {
          const [xmin, xmax] = chartDomain(chart.data.map(([x]) => x));
          const [ymin, ymax] = chartDomain(chart.data.map(([, y]) => y));
          const xTicks = chartTicks(xmin, xmax)!, yTicks = chartTicks(ymin, ymax)!;
          // Leave a little room between extreme points and the axes.
          const x = (n: number) => 88 + 324 * (n - xmin) / (xmax - xmin);
          const y = (n: number) => 188 - 150 * (n - ymin) / (ymax - ymin);
          return <g>
            {[0, 0.5, 1].map((t, i) => <g key={t}>
              <line x1="76" x2="424" y1={y(ymin + t * (ymax-ymin))} y2={y(ymin + t * (ymax-ymin))} stroke="#dbeafe" />
              <text x="68" y={y(ymin + t * (ymax-ymin)) + 4} textAnchor="end" fontSize="11" fill="#475569">{yTicks[i]}</text>
              <text x={x(xmin + t * (xmax-xmin))} y="216" textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"} fontSize="11" fill="#475569">{xTicks[i]}</text>
            </g>)}
            <path d="M 76 28 V 198 H 424" fill="none" stroke="#64748b" strokeWidth="1.2" />
            {chart.data.map(([a, b], index) => <circle key={index} cx={x(a)} cy={y(b)} r="5" fill="#2563eb" stroke="white" strokeWidth="1.5"><title>{`${chart.x}: ${a}; ${chart.y}: ${b}`}</title></circle>)}
            <text x="250" y="246" textAnchor="middle" fontSize="12" fill="#334155">{chart.x}</text>
            <text x="16" y="113" textAnchor="middle" fontSize="12" fill="#334155" transform="rotate(-90 16 113)">{chart.y}</text>
          </g>;
        })() : (() => {
          const [min, max] = chartDomain(chart.data.map(([, n]) => n), true);
          const ticks = chartTicks(min, max)!;
          const x = (n: number) => 154 + 260 * (n - min) / (max - min);
          const zero = x(0), bottom = 36 + chart.data.length * 31;
          return <g>
            <text x="142" y="14" textAnchor="end" fontSize="11" fill="#475569">{chart.x}</text>
            <line x1={zero} x2={zero} y1="23" y2={bottom} stroke="#64748b" strokeWidth="1.2" />
            {chart.data.map(([name, value], index) => {
              const y = 31 + index * 31, pos = x(value), left = Math.min(pos, zero);
              return <g key={name}>
                <text x="142" y={y + 14} textAnchor="end" fontSize="12" fill="#334155">{name}</text>
                <rect x={left} y={y} width={Math.abs(pos-zero)} height="20" rx="4" fill="#3b82f6"><title>{`${name}: ${value}`}</title></rect>
              </g>;
            })}
            {[0, 0.5, 1].map((t, i) => <text key={t} x={154 + 260*t} y={bottom + 15} textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"} fontSize="11" fill="#475569">{ticks[i]}</text>)}
            <text x="284" y={height - 8} textAnchor="middle" fontSize="12" fill="#334155">{chart.y}</text>
          </g>;
        })()}
      </svg>
    </div>
    <details className="mt-1 text-xs text-slate-600"><summary className="cursor-pointer">Chart values</summary>
      <ul className="mt-2 list-disc pl-5">{pairs.map((pair, index) => <li key={index}>{pair}</li>)}</ul>
    </details>
  </figure>;
}

function UnavailableDiagram({ source, pending }: { source: string; pending: boolean }) {
  if (pending) return <div role="status" className="my-3 text-xs text-slate-500">Preparing diagram…</div>;
  return <div className="my-3 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
    <p>Diagram could not be displayed.</p>
    <details className="mt-2"><summary className="cursor-pointer">Show diagram source</summary>
      <pre className="mt-2 overflow-x-auto whitespace-pre-wrap">{source.slice(0, MAX_DIAGRAM_CHARS)}</pre>
    </details>
  </div>;
}

export function TutorMarkdown({ text, allowDiagrams = false, streaming = false }: { text: string; allowDiagrams?: boolean; streaming?: boolean }) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const fence = line.match(/^\s*(`{3,}|~{3,})/);
    if (fence) {
      const start = index;
      const marker = fence[1][0];
      const minimum = fence[1].length;
      const content: string[] = [];
      while (++index < lines.length) {
        const closing = lines[index].trim();
        if (closing.length >= minimum && [...closing].every((c) => c === marker)) break;
        content.push(lines[index]);
      }
      const language = line.slice(line.indexOf(fence[1]) + fence[1].length).trim().toLowerCase();
      const languageToken = language.split(/\s+/, 1)[0];
      const languages = ["mermaid", "tutor-chart"];
      const isDiagram = languages.includes(languageToken) || (streaming && languageToken.length > 0 && languages.some((name) => name.startsWith(languageToken)));
      if (isDiagram) {
        if (allowDiagrams) {
          const diagramSource = content.join("\n");
          const complete = index < lines.length;
          const diagram = complete && languageToken === "mermaid" ? parseTutorFlowchart(diagramSource) : null;
          const chart = complete && languageToken === "tutor-chart" ? parseTutorChart(diagramSource) : null;
          blocks.push(diagram ? <TutorDiagram key={start} diagram={diagram} /> : chart ? <TutorChartGraphic key={start} chart={chart} />
            : <UnavailableDiagram key={start} source={diagramSource} pending={!complete && streaming} />);
        }
      } else {
        blocks.push(<pre key={start} className="overflow-x-auto whitespace-pre rounded bg-slate-100 p-2"><code>{content.join("\n")}</code></pre>);
      }
      continue;
    }

    const trimmed = line.trimStart();
    const opener = trimmed.startsWith("$$") ? "$$" : trimmed.startsWith("\\[") ? "\\[" : "";
    if (opener) {
      const delimiter = opener === "$$" ? "$$" : "\\]";
      const firstPart = trimmed.slice(opener.length);
      let end = index;
      let closingAt = findClosing(firstPart, delimiter, 0);
      while (closingAt < 0 && ++end < lines.length) closingAt = findClosing(lines[end], delimiter, 0);
      const closingLine = end === index ? firstPart : lines[end] || "";
      if (end < lines.length && closingAt >= 0 && !closingLine.slice(closingAt + delimiter.length).trim()) {
        const source = lines.slice(index, end + 1).join("\n");
        const tex = end === index ? firstPart.slice(0, closingAt)
          : [firstPart, ...lines.slice(index + 1, end), closingLine.slice(0, closingAt)].join("\n");
        blocks.push(<div key={index} className="overflow-x-auto"><MathExpression tex={tex} source={source} display /></div>);
        index = end;
        continue;
      }
    }

    const heading = line.match(/^\s{0,3}#{1,6}\s+(.+)$/);
    if (heading) {
      blocks.push(<div key={index} role="heading" aria-level={3} className="mt-3 font-semibold text-slate-900">{inline(heading[1])}</div>);
      continue;
    }
    const bullet = line.match(/^\s*[-*+]\s+(.+)$/);
    const numbered = line.match(/^\s*(\d+[.)])\s+(.+)$/);
    if (bullet || numbered) {
      const start = index;
      const items: ReactNode[] = [];
      const ordered = Boolean(numbered);
      while (index < lines.length) {
        const match = ordered
          ? lines[index].match(/^\s*(\d+)[.)]\s+(.+)$/)
          : lines[index].match(/^\s*[-*+]\s+(.+)$/);
        if (!match) break;
        const item = ordered ? match[2] : match[1];
        items.push(<li key={index} value={ordered ? Number(match[1]) : undefined}>{inline(item)}</li>);
        index++;
      }
      index--;
      blocks.push(ordered
        ? <ol key={start} className="list-decimal pl-7">{items}</ol>
        : <ul key={start} className="list-disc pl-7">{items}</ul>);
      continue;
    }
    blocks.push(<div key={index} className="whitespace-pre-wrap min-h-[0.5em]">{inline(line)}</div>);
  }
  return <div className="text-sm leading-7">{blocks}</div>;
}
