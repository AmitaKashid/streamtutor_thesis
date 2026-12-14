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

function buildTutorFlowchart(source: string): Diagram | null {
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
  for (const [id, targets] of outgoing) {
    if (targets.length < 2) continue;
    const branches = edges.filter((edge) => edge.from === id);
    const labels = branches.map((edge) => edge.label.trim().toLowerCase());
    const nonempty = labels.filter(Boolean);
    // Two branches with the same label cannot identify a unique path. If a
    // question labels some branches, leaving the others blank is ambiguous.
    if (new Set(nonempty).size !== nonempty.length) return null;
    const node = nodes.get(id)!;
    if ((node.shape === "decision" || node.label!.endsWith("?")) && nonempty.length && nonempty.length !== labels.length) return null;
  }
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
    const questionBranch = node.shape === "box" && node.label!.endsWith("?") && outgoing.get(id)!.length > 1;
    positioned.push({ id, label: node.label!, shape: questionBranch ? "decision" : node.shape, level: depth,
      x: horizontal ? 120 + depth * 220 : (width - row.length * 220) / 2 + column * 220 + 110,
      y: horizontal ? 40 : 40 + depth * 132 });
  }
  return { nodes: positioned, edges, width,
    height: horizontal ? 80 : 80 + (rows.length - 1) * 132,
    layout: horizontal ? "horizontal" : "vertical" };
}

type DiagramIssue = "repeated-question" | "template-placeholders" | "unverified-tree" | "coded-branch" | "invalid-tree" | "invalid-matrix";

function flowchartQualityIssue(diagram: Diagram, answer = ""): DiagramIssue | null {
  const normalize = (label: string) => label.normalize("NFKC").trim().toLowerCase()
    .replace(/[?!.,:;…]+$/u, "").trim().replace(/\s+/g, " ");
  const byId = new Map(diagram.nodes.map((node) => [node.id, node]));
  const outgoing = new Map(diagram.nodes.map((node) => [node.id, 0]));
  for (const edge of diagram.edges) outgoing.set(edge.from, outgoing.get(edge.from)! + 1);
  for (const edge of diagram.edges) {
    const from = byId.get(edge.from)!, to = byId.get(edge.to)!;
    const fromLabel = normalize(from.label);
    // A question with one unlabeled edge to an identical terminal outcome
    // adds no visible decision. Do not silently rewrite what the model said.
    if (outgoing.get(from.id) === 1 && outgoing.get(to.id) === 0 && !edge.label &&
        /\?\s*$/.test(from.label) && fromLabel && fromLabel === normalize(to.label)) return "repeated-question";
  }
  const labels = new Set(diagram.nodes.map((node) => normalize(node.label)));
  if (diagram.nodes.length === 3 && diagram.edges.length === 2 &&
      ["question", "outcome one", "outcome two"].every((label) => labels.has(label))) return "template-placeholders";
  const branches = [...outgoing.values()].some((count) => count > 1);
  // A code such as I30 cannot establish what an attribute means, nor which
  // values or outcomes it has. The browser has no verified source table here.
  if (branches && diagram.nodes.some((node) => /\b[A-Za-z]{1,2}\d{1,4}\b/.test(node.label))) return "coded-branch";
  // Free-form Mermaid does not carry the data needed to check a learned tree.
  // Keep ordinary process flowcharts; require the computed example format for
  // decision-tree answers. This is a conservative presentation check, not a
  // general-purpose factuality verifier.
  if (branches && /\btrees?\b/i.test(answer)) return "unverified-tree";
  return null;
}

export function parseTutorFlowchart(source: string): Diagram | null {
  const diagram = buildTutorFlowchart(source);
  return diagram && !flowchartQualityIssue(diagram) ? diagram : null;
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

type TreeCount = { label: string; count: number };
type TreeNode = { size: number; counts: TreeCount[]; prediction: string | null;
  feature: string | null; children: { value: string; node: TreeNode }[] };
type TutorTree = { title: string; features: string[]; target: string; rows: string[][]; root: TreeNode };

// Compute the graph from the shown rows: the model supplies no splits, counts
// or predicted classes. Only small categorical toy data are supported. This
// checks arithmetic and paths, not whether the data or prose are true.
export function parseTutorTree(source: string): TutorTree | null {
  if (!source || source.length > MAX_DIAGRAM_CHARS) return null;
  let raw: unknown;
  try { raw = JSON.parse(source); } catch { return null; }
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const value = raw as Record<string, unknown>;
  const label = (v: unknown, limit: number): v is string => typeof v === "string" &&
    v.trim().length > 0 && v.trim().length <= limit && !/[\u0000-\u001f\u007f]/.test(v);
  const key = (v: string) => v.normalize("NFKC").trim().toLocaleLowerCase("en-US");
  if (value.origin !== "hypothetical" || !label(value.title, 60) || !label(value.target, 24) ||
      !Array.isArray(value.features) || value.features.length < 1 || value.features.length > 3 ||
      !value.features.every((feature) => label(feature, 24) && !/\b[A-Za-z]{1,2}\d{1,4}\b/.test(feature))) return null;
  const features = (value.features as string[]).map((x) => x.trim());
  if (new Set(features.map(key)).size !== features.length || features.some((f) => key(f) === key(value.target as string))) return null;
  if (!Array.isArray(value.rows) || value.rows.length < 4 || value.rows.length > 12 ||
      !value.rows.every((row) => Array.isArray(row) && row.length === features.length + 1 &&
        row.every((cell, index) => label(cell, index === features.length ? 24 : 18)))) return null;
  const rows = (value.rows as string[][]).map((row) => row.map((cell) => cell.trim()));
  for (let column = 0; column <= features.length; column++) {
    if (new Set(rows.map((row) => key(row[column]))).size > (column === features.length ? 4 : 3)) return null;
  }
  const counts = (indices: number[]): TreeCount[] => {
    const groups = new Map<string, TreeCount>();
    for (const index of indices) {
      const label = rows[index][features.length], k = key(label);
      if (!groups.has(k)) groups.set(k, { label, count: 0 });
      groups.get(k)!.count++;
    }
    return [...groups.values()].sort((a, b) => b.count - a.count);
  };
  const entropy = (groups: TreeCount[], total: number) => groups.reduce((sum, item) => {
    const p = item.count / total;
    return sum - p * Math.log2(p);
  }, 0);
  let nodeCount = 0;
  const build = (indices: number[], remaining: number[], depth: number): TreeNode => {
    nodeCount++;
    const outcomes = counts(indices);
    const prediction = outcomes.length === 1 || outcomes[0].count > outcomes[1].count ? outcomes[0].label : null;
    const node: TreeNode = { size: indices.length, counts: outcomes, prediction, feature: null, children: [] };
    if (outcomes.length < 2 || !remaining.length || depth >= 3) return node;
    const initial = entropy(outcomes, indices.length);
    let bestGain = 1e-10, chosen = -1;
    let bestGroups: { value: string; indices: number[] }[] = [];
    for (const column of remaining) {
      const groups = new Map<string, { value: string; indices: number[] }>();
      for (const i of indices) {
        const k = key(rows[i][column]);
        if (!groups.has(k)) groups.set(k, { value: rows[i][column], indices: [] });
        groups.get(k)!.indices.push(i);
      }
      if (groups.size < 2) continue;
      const parts = [...groups.values()];
      const gain = initial - parts.reduce((sum, part) => sum +
        part.indices.length / indices.length * entropy(counts(part.indices), part.indices.length), 0);
      // Strictly greater means ties use the input feature order deterministically.
      if (gain > bestGain + 1e-10) { bestGain = gain; chosen = column; bestGroups = parts; }
    }
    if (chosen < 0) return node;
    node.feature = features[chosen];
    node.children = bestGroups.map((part) => ({ value: part.value,
      node: build(part.indices, remaining.filter((column) => column !== chosen), depth + 1) }));
    return node;
  };
  const root = build(rows.map((_, i) => i), features.map((_, i) => i), 0);
  if (!root.feature || nodeCount > 7) return null;
  return { title: value.title.trim(), features, target: value.target.trim(), rows, root };
}

// Only suppress a second graph when every node and branch can be matched to
// the same calculated tree. Ambiguous wording fails closed rather than being
// silently treated as a duplicate.
function duplicatesTree(diagram: Diagram, tree: TutorTree): boolean {
  const normalize = (value: string) => value.normalize("NFKC").trim().toLowerCase()
    .replace(/[?!.,:;…]+$/u, "").trim().replace(/\s+/g, " ");
  const featureMatches = (label: string, feature: string) => {
    const expected = normalize(feature), raw = normalize(label);
    if (raw === expected) return true;
    const candidate = raw.replace(/^(?:is|are)\s+(?:it|the)\s+/, "").replace(/^check\s+/, "");
    if (/\b(?:not|no|never|without)\b/.test(candidate)) return false;
    return candidate === expected || candidate === `${expected}ing` || candidate === `${expected}y`;
  };
  const outcomeMatches = (label: string, prediction: string | null) => {
    if (/\?\s*$/.test(label)) return false;
    const raw = normalize(label), expected = normalize(prediction ?? "no prediction"), target = normalize(tree.target);
    return raw === expected || raw === `${target}: ${expected}` || raw === `predict ${expected}`;
  };
  const byId = new Map(diagram.nodes.map((node) => [node.id, node]));
  const targets = new Set(diagram.edges.map((edge) => edge.to));
  const roots = diagram.nodes.filter((node) => !targets.has(node.id));
  if (roots.length !== 1) return false;
  const visited = new Set<string>();
  const visit = (node: TreeNode, id: string): boolean => {
    if (visited.has(id)) return false;
    visited.add(id);
    const actual = byId.get(id);
    if (!actual) return false;
    const edges = diagram.edges.filter((edge) => edge.from === id);
    if (!node.feature) return !edges.length && outcomeMatches(actual.label, node.prediction);
    if (!featureMatches(actual.label, node.feature) || edges.length !== node.children.length) return false;
    for (const child of node.children) {
      const match = edges.filter((edge) => normalize(edge.label) === normalize(child.value));
      if (match.length !== 1 || !visit(child.node, match[0].to)) return false;
    }
    return true;
  };
  return visit(tree.root, roots[0].id) && visited.size === diagram.nodes.length;
}

function supportedTrees(text: string): TutorTree[] {
  const trees: TutorTree[] = [];
  const lines = text.split("\n");
  for (let index = 0; index < lines.length; index++) {
    const fence = lines[index].match(/^\s*(`{3,}|~{3,})/);
    if (!fence) continue;
    const marker = fence[1][0], minimum = fence[1].length;
    const language = lines[index].slice(lines[index].indexOf(fence[1]) + minimum).trim().toLowerCase();
    const content: string[] = [];
    while (++index < lines.length) {
      const closing = lines[index].trim();
      if (closing.length >= minimum && [...closing].every((c) => c === marker)) break;
      content.push(lines[index]);
    }
    if (language === "tutor-tree" && index < lines.length) {
      const tree = parseTutorTree(content.join("\n"));
      if (tree) trees.push(tree);
      if (trees.length >= 4) break;
    }
  }
  return trees;
}

function nearbyDiagramContext(lines: string[], start: number): string {
  return lines.slice(Math.max(0, start - 8), start).join("\n").slice(-700);
}

// A delivery acknowledgement must not claim a hidden, invalid, or incomplete
// diagram was presented. Ordinary code blocks are outside this check.
export function diagramsPresented(text: string, allowDiagrams: boolean): boolean {
  const lines = text.split("\n");
  const trees = supportedTrees(text);
  for (let index = 0; index < lines.length; index++) {
    const fence = lines[index].match(/^\s*(`{3,}|~{3,})/);
    if (!fence) continue;
    const start = index;
    const language = lines[index].slice(lines[index].indexOf(fence[1]) + fence[1].length).trim().toLowerCase().split(/\s+/, 1)[0];
    const marker = fence[1][0], minimum = fence[1].length;
    const content: string[] = [];
    while (++index < lines.length) {
      const closing = lines[index].trim();
      if (closing.length >= minimum && [...closing].every((c) => c === marker)) break;
      content.push(lines[index]);
    }
    const graph = language === "mermaid" && index < lines.length ? buildTutorFlowchart(content.join("\n")) : null;
    const duplicate = graph && !flowchartQualityIssue(graph) && trees.some((tree) => duplicatesTree(graph, tree));
    if (duplicate && allowDiagrams) continue;
    if ((language === "mermaid" || language === "tutor-chart" || language === "tutor-tree" ||
         language === "tutor-tree-invalid" || language === "tutor-matrix" || language === "tutor-matrix-invalid") &&
        (!allowDiagrams || index >= lines.length ||
         !(language === "mermaid" ? graph && !flowchartQualityIssue(graph, nearbyDiagramContext(lines, start))
           : language === "tutor-tree" ? parseTutorTree(content.join("\n"))
           : language === "tutor-chart" ? parseTutorChart(content.join("\n")) : null))) return false;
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

// Text alternatives describe complete paths using the same nodes and edges;
// they do not infer conditions or alter the model-provided diagram.
function diagramPaths(diagram: Diagram): string[] | null {
  const byId = new Map(diagram.nodes.map((node) => [node.id, node]));
  const targets = new Set(diagram.edges.map((edge) => edge.to));
  const root = diagram.nodes.find((node) => !targets.has(node.id));
  if (!root) return null;
  const paths: string[] = [];
  let overflow = false;
  const visit = (id: string, text: string) => {
    if (overflow) return;
    const edges = diagram.edges.filter((edge) => edge.from === id);
    if (!edges.length) {
      if (paths.length === 12) overflow = true;
      else paths.push(text);
      return;
    }
    for (const edge of edges) {
      const step = edge.label ? ` — ${edge.label} → ` : " → ";
      visit(edge.to, text + step + byId.get(edge.to)!.label);
    }
  };
  visit(root.id, root.label);
  return overflow ? null : paths;
}

type PositionedTreeNode = { node: TreeNode; x: number; y: number; id: string };
type PositionedTreeEdge = { from: PositionedTreeNode; to: PositionedTreeNode; label: string };

function treeLayout(root: TreeNode) {
  const width = (node: TreeNode): number => Math.max(132, node.children.reduce((sum, child) => sum + width(child.node), 0)
    + Math.max(0, node.children.length - 1) * 14);
  const nodes: PositionedTreeNode[] = [], edges: PositionedTreeEdge[] = [];
  const visit = (node: TreeNode, left: number, depth: number, id: string): PositionedTreeNode => {
    const nodeWidth = width(node);
    const item = { node, x: left + nodeWidth / 2, y: 38 + depth * 110, id };
    nodes.push(item);
    let childLeft = left + (nodeWidth - (node.children.reduce((sum, child) => sum + width(child.node), 0)
      + Math.max(0, node.children.length - 1) * 14)) / 2;
    node.children.forEach((child, index) => {
      const next = visit(child.node, childLeft, depth + 1, `${id}-${index}`);
      edges.push({ from: item, to: next, label: child.value });
      childLeft += width(child.node) + 14;
    });
    return item;
  };
  visit(root, 12, 0, "root");
  return { nodes, edges, width: width(root) + 24, height: Math.max(...nodes.map((node) => node.y)) + 40 };
}

function treeLabelLines(label: string): string[] {
  const lines: string[] = [];
  for (const word of label.split(/\s+/)) for (const part of word.match(/.{1,16}/gu) || []) {
    const last = lines.length - 1;
    if (last >= 0 && lines[last].length + 1 + part.length <= 16) lines[last] += ` ${part}`;
    else lines.push(part);
  }
  return lines;
}

function TutorTreeGraphic({ tree }: { tree: TutorTree }) {
  const id = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const layout = treeLayout(tree.root);
  const paths: string[] = [];
  const describe = (node: TreeNode, steps: string[]) => {
    if (!node.children.length) {
      const result = node.prediction === null ? "tied classes; no prediction" : `predict ${node.prediction}`;
      paths.push(`${steps.join("; ")} → ${result} (${node.counts.map((c) => `${c.count} ${c.label}`).join(", ")})`);
    } else for (const child of node.children) describe(child.node, [...steps, `${node.feature} = ${child.value}`]);
  };
  describe(tree.root, []);
  return <figure className="my-4 w-fit max-w-full rounded-2xl border border-slate-200 bg-slate-50/70 p-4 shadow-sm">
    <figcaption className="mb-3">
      <div className="text-[11px] font-semibold uppercase tracking-wide text-blue-700">Illustrative decision tree</div>
      <div className="mt-1 text-sm font-semibold text-slate-900">{tree.title}</div>
      <div className="mt-1 text-xs text-slate-600">Built from {tree.rows.length} hypothetical examples · predict {tree.target}</div>
    </figcaption>
    <div className="max-w-full overflow-x-auto" tabIndex={0} aria-label="Decision tree; scroll if needed">
      <svg role="img" aria-labelledby={`${id}-title ${id}-desc`} viewBox={`0 0 ${layout.width} ${layout.height}`}
        width={layout.width} height={layout.height} style={{ display: "block", maxWidth: "100%", height: "auto", marginInline: "auto", minWidth: Math.min(430, layout.width) }}>
        <title id={`${id}-title`}>{tree.title}</title><desc id={`${id}-desc`}>{paths.join(". ")}</desc>
        <defs><marker id={`${id}-arrow`} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#94a3b8" /></marker></defs>
        {layout.edges.map((edge, index) => {
          const y1 = edge.from.y + 32, y2 = edge.to.y - 35, mid = (y1 + y2) / 2, x = (edge.from.x + edge.to.x) / 2;
          const chipWidth = Math.min(130, Math.max(28, edge.label.length * 6.2 + 12));
          return <g key={index}><path d={`M ${edge.from.x} ${y1} C ${edge.from.x} ${mid}, ${edge.to.x} ${mid}, ${edge.to.x} ${y2}`}
            fill="none" stroke="#94a3b8" strokeWidth="1.5" markerEnd={`url(#${id}-arrow)`} />
            <rect x={x-chipWidth/2} y={mid-10} width={chipWidth} height="20" rx="10" fill="#fff" stroke="#e2e8f0" />
            <text x={x} y={mid+4} textAnchor="middle" fontSize="11" fill="#334155">{edge.label}</text></g>;
        })}
        {layout.nodes.map(({ node, x, y, id: nodeId }) => {
          const split = !!node.feature;
          const headline = split ? node.feature! : node.prediction ?? "No prediction";
          const lines = treeLabelLines(headline);
          const detail = node.counts.map((c) => `${c.count} ${c.label}`).join(", ");
          const badge = split ? `SPLIT · ${node.size} cases` : node.prediction === null ? "MIXED" : `PREDICT · ${node.counts[0].count}/${node.size}`;
          return <g key={nodeId}><title>{`${split ? `Split: ${headline}` : `Prediction: ${headline}`}. ${detail}.`}</title>
            <rect x={x-64} y={y-31} width="128" height="62" rx="12" fill={split ? "#eff6ff" : "#f0fdfa"} stroke={split ? "#93c5fd" : "#5eead4"} strokeWidth="1.2" />
            <text x={x} y={y-13} textAnchor="middle" fontSize="9" fontWeight="600" fill={split ? "#1d4ed8" : "#0f766e"}>{badge}</text>
            <text x={x} y={y + 6 - (lines.length-1)*6} textAnchor="middle" fontSize="12" fontWeight="500" fill="#0f172a">
              {lines.map((line, index) => <tspan key={index} x={x} dy={index ? 12 : 0}>{line}</tspan>)}
            </text></g>;
        })}
      </svg>
    </div>
    <p className="mt-3 text-xs leading-5 text-slate-600">The numbers show how many example rows reach each prediction. These model-generated examples are not verified course data.</p>
    <details className="mt-2 text-xs text-slate-600"><summary className="cursor-pointer font-medium text-slate-700">View paths and example data</summary>
      <ul className="mt-2 list-disc space-y-1 pl-5">{paths.map((path, index) => <li key={index}>{path}</li>)}</ul>
      <div className="mt-3 max-w-full overflow-x-auto"><table className="border-collapse text-left"><thead><tr>{[...tree.features, tree.target].map((heading) =>
        <th key={heading} scope="col" className="border-b border-slate-300 px-2 py-1 font-semibold">{heading}</th>)}</tr></thead>
        <tbody>{tree.rows.map((row, i) => <tr key={i}>{row.map((cell, j) => <td key={j} className="border-b border-slate-200 px-2 py-1">{cell}</td>)}</tr>)}</tbody></table></div>
      <p className="mt-2">Categorical splits maximize information gain on these rows; tied splits use feature order. A leaf with tied leading classes has no prediction. This is a toy training example, not a guarantee about new cases.</p>
    </details>
  </figure>;
}

function TutorDiagram({ diagram }: { diagram: Diagram }) {
  const id = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const byId = new Map(diagram.nodes.map((node) => [node.id, node]));
  const description = diagram.edges.map((edge) => {
    const from = byId.get(edge.from)!.label, to = byId.get(edge.to)!.label;
    return `${from}${edge.label ? `, ${edge.label},` : ""} leads to ${to}.`;
  });
  const paths = diagramPaths(diagram) || description;
  const outgoing = new Set(diagram.edges.map((edge) => edge.from));
  const hasDecision = diagram.nodes.some((node) => node.shape === "decision" && diagramLines(node.label).length <= 2);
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
          const decision = node.shape === "decision" && lines.length <= 2;
          const endpoint = !outgoing.has(node.id) && !decision;
          return <g key={node.id}>
            <title>{`${decision ? "Decision" : endpoint ? "End point" : "Step"}: ${node.label}`}</title>
            {decision ? <path d={`M ${node.x} ${node.y-34} L ${node.x+94} ${node.y} L ${node.x} ${node.y+34} L ${node.x-94} ${node.y} Z`} fill="#eff6ff" stroke="#2563eb" strokeWidth="1.5" />
              : <rect x={node.x-86} y={node.y-34} width="172" height="68" rx={node.shape === "round" ? "30" : "12"} fill={endpoint ? "#f0fdfa" : "#fff"} stroke={endpoint ? "#0f766e" : "#64748b"} strokeWidth="1.5" />}
            <text x={node.x} y={node.y - (lines.length - 1) * lineHeight / 2 + 4} textAnchor="middle" fontSize={lines.length > 4 ? 10 : 12} fill="#0f172a">
              {lines.map((line, index) => <tspan key={index} x={node.x} dy={index ? lineHeight : 0}>{line}</tspan>)}
            </text>
          </g>;
        })}
      </svg>
    </div>
    <figcaption className="mt-2 text-xs font-medium text-slate-600">Explanation diagram · model-generated illustration</figcaption>
    {hasDecision ? <p className="mt-1 text-xs text-slate-600">Diamonds mark decisions; tinted boxes mark end points.</p> : null}
    <details className="mt-1 text-xs text-slate-600"><summary className="cursor-pointer">Diagram as text</summary>
      <ul className="mt-2 list-disc pl-5">{paths.map((item, index) => <li key={index}>{item}</li>)}</ul>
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

function UnavailableDiagram({ source, pending, issue }: { source: string; pending: boolean; issue?: DiagramIssue | null }) {
  if (pending) return <div role="status" className="my-3 text-xs text-slate-500">Preparing diagram…</div>;
  let treeRows: number | null = null;
  if (issue === "invalid-tree") {
    try { const parsed = JSON.parse(source); if (Array.isArray(parsed?.rows)) treeRows = parsed.rows.length; } catch { /* malformed input */ }
  }
  return <div className="my-3 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
    <p>{issue === "repeated-question" ? "Diagram omitted: a question repeats its only outcome."
      : issue === "template-placeholders" ? "Diagram omitted: its labels are only template placeholders."
      : issue === "coded-branch" ? "Diagram omitted: the dataset codes and their branches could not be verified against a source."
      : issue === "unverified-tree" ? "Tree omitted: its branches could not be checked against example data. Ask for a small hypothetical tree built from rows."
      : issue === "invalid-tree" && treeRows !== null && treeRows > 12 ? `Tree not displayed: the example has ${treeRows} rows; the current limit is 12. No rows were discarded.`
      : issue === "invalid-tree" ? "Tree not displayed: its example data could not be validated."
      : issue === "invalid-matrix" ? "Matrix not displayed: its class labels or counts could not be validated."
      : "Diagram could not be displayed."}</p>
    <details className="mt-2"><summary className="cursor-pointer">Show diagram source</summary>
      <pre className="mt-2 overflow-x-auto whitespace-pre-wrap">{source.slice(0, MAX_DIAGRAM_CHARS)}</pre>
    </details>
  </div>;
}

type TableAlignment = "left" | "center" | "right";
type TutorTable = { headers: string[]; alignments: TableAlignment[]; rows: string[][]; end: number; pending: boolean };

// Inline code and balanced math may contain a vertical bar that is not a
// column separator. Model output is never treated as HTML.
function unescapeTablePipes(value: string): string {
  let result = "";
  for (let i = 0; i < value.length; i++) {
    if (value[i] === "|" && isEscaped(value, i)) result = result.slice(0, -1);
    result += value[i];
  }
  return result;
}

function splitTableRow(line: string): string[] | null {
  let value = line.trim();
  if (!value || !value.includes("|") || value.length > 4096) return null;
  let hasPipe = false;
  if (value.startsWith("|")) { value = value.slice(1); hasPipe = true; }
  if (value.endsWith("|") && !isEscaped(value, value.length - 1)) { value = value.slice(0, -1); hasPipe = true; }
  const cells: string[] = [];
  let cell = "";
  for (let i = 0; i < value.length;) {
    let opening = "", closing = "";
    if (!isEscaped(value, i) && value[i] === "`") { opening = closing = "`"; }
    else if (!isEscaped(value, i) && value.startsWith("\\(", i)) { opening = "\\("; closing = "\\)"; }
    else if (!isEscaped(value, i) && value.startsWith("\\[", i)) { opening = "\\["; closing = "\\]"; }
    else if (!isEscaped(value, i) && value.startsWith("$$", i)) { opening = closing = "$$"; }
    else if (!isEscaped(value, i) && value[i] === "$" && value[i + 1] && !/\s/.test(value[i + 1])) { opening = closing = "$"; }
    if (opening) {
      const end = opening === "`" ? value.indexOf("`", i + 1) : findClosing(value, closing, i + opening.length);
      if (end > i + opening.length) {
        cell += unescapeTablePipes(value.slice(i, end + closing.length));
        i = end + closing.length;
        continue;
      }
    }
    if (value[i] === "|" && !isEscaped(value, i)) {
      cells.push(cell.trim()); cell = ""; hasPipe = true; i++; continue;
    }
    if (value[i] === "|" && isEscaped(value, i)) cell = cell.slice(0, -1);
    cell += value[i++];
  }
  cells.push(cell.trim());
  return hasPipe ? cells : null;
}

function parseTutorTable(lines: string[], start: number, streaming: boolean): TutorTable | null {
  const headers = splitTableRow(lines[start]);
  if (!headers) return null;
  const delimiter = start + 1 < lines.length ? splitTableRow(lines[start + 1]) : null;
  if (!delimiter || headers.length < 2 || headers.length > 12 || headers.length !== delimiter.length ||
      delimiter.some((part) => !/^:?-+:?$/.test(part)) || (streaming && start + 1 === lines.length - 1)) return null;
  const alignments: TableAlignment[] = delimiter.map((part) =>
    part.startsWith(":") && part.endsWith(":") ? "center" : part.endsWith(":") ? "right" : "left");
  const rows: string[][] = [];
  let end = start + 1;
  let pending = false;
  for (let i = start + 2; i < lines.length; i++) {
    if (!lines[i].trim()) break;
    const cells = splitTableRow(lines[i]);
    if (!cells) break;
    if (streaming && i === lines.length - 1) { pending = true; end = i; break; }
    // Never discard extra cells: leave the original line available as text.
    if (cells.length > headers.length) break;
    while (cells.length < headers.length) cells.push("");
    rows.push(cells);
    end = i;
  }
  return { headers, alignments, rows, end, pending };
}

function confusionMatrixStatus(table: TutorTable): { recognized: boolean; inconsistent: boolean } {
  const none = { recognized: false, inconsistent: false };
  if (table.headers.length !== 3 || table.rows.length !== 2) return none;
  const corner = table.headers[0];
  const actual = /\b(?:actual|true|ground\s+truth)\b/i;
  const predicted = /\bpredicted\b/i;
  const actualAt = corner.search(actual), predictedAt = corner.search(predicted);
  let actualInRows: boolean;
  if (actualAt >= 0 && predictedAt >= 0) actualInRows = actualAt < predictedAt;
  else if (actualAt >= 0 && table.headers.slice(1).every((h) => predicted.test(h))) actualInRows = true;
  else if (predictedAt >= 0 && table.headers.slice(1).every((h) => actual.test(h))) actualInRows = false;
  else if (table.rows.every((row) => actual.test(row[0])) && table.headers.slice(1).every((h) => predicted.test(h))) actualInRows = true;
  else if (table.rows.every((row) => predicted.test(row[0])) && table.headers.slice(1).every((h) => actual.test(h))) actualInRows = false;
  else return none;
  const polarity = (text: string): "positive" | "negative" | null => {
    const positive = /\b(?:positive|pos)\b/i.test(text), negative = /\b(?:negative|neg)\b/i.test(text);
    return positive === negative ? null : positive ? "positive" : "negative";
  };
  const columns = table.headers.slice(1).map(polarity), rows = table.rows.map((row) => polarity(row[0]));
  if (columns.includes(null) || rows.includes(null) || new Set(columns).size !== 2 || new Set(rows).size !== 2) return none;
  let inconsistent = false;
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    const actualClass = actualInRows ? rows[i] : columns[j];
    const predictedClass = actualInRows ? columns[j] : rows[i];
    const expected = actualClass === "positive" ? (predictedClass === "positive" ? "TP" : "FN")
      : (predictedClass === "positive" ? "FP" : "TN");
    const cell = table.rows[i][j + 1];
    const labels = (cell.match(/\b(?:TP|TN|FP|FN)\b/gi) || []).map((s) => s.toUpperCase());
    for (const match of cell.matchAll(/\b(true|false)\s+(positive|negative)s?\b/gi)) {
      labels.push(match[1][0].toUpperCase() + match[2][0].toUpperCase());
    }
    if (labels.some((label) => label !== expected)) inconsistent = true;
  }
  return { recognized: true, inconsistent };
}

function TutorTableView({ table }: { table: TutorTable }) {
  const matrix = confusionMatrixStatus(table);
  return <div className="my-4 max-w-full">
    {matrix.inconsistent ? <p role="alert" className="mb-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
      Confusion-matrix labels may not match the stated axes. Check the positive and negative labels before using this table.
    </p> : null}
    <div className="w-fit max-w-full overflow-x-auto rounded-lg border border-slate-200" tabIndex={0} role="region" aria-label="Scrollable tutor answer table">
      <table className="min-w-[320px] border-collapse text-sm leading-6">
        <caption className="sr-only">Tutor answer table</caption>
        <thead className="bg-blue-50 text-slate-900"><tr>{table.headers.map((value, i) =>
          <th key={i} scope="col" className="border-b border-slate-200 px-4 py-2 font-semibold" style={{ textAlign: table.alignments[i] }}>{inline(value)}</th>)}</tr></thead>
        <tbody className="bg-white text-slate-800">{table.rows.map((row, i) => <tr key={i} className="border-b border-slate-100 last:border-0">
          {row.map((value, j) => matrix.recognized && j === 0
            ? <th key={j} scope="row" className="px-4 py-2 font-medium" style={{ textAlign: table.alignments[j] }}>{inline(value)}</th>
            : <td key={j} className="px-4 py-2 align-top" style={{ textAlign: table.alignments[j] }}>{inline(value)}</td>)}
        </tr>)}
        {table.pending ? <tr><td colSpan={table.headers.length} className="px-4 py-2 text-xs text-slate-500" role="status">Preparing table row…</td></tr> : null}</tbody>
      </table>
    </div>
  </div>;
}

export function TutorMarkdown({ text, allowDiagrams = false, streaming = false }: { text: string; allowDiagrams?: boolean; streaming?: boolean }) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  const trees = supportedTrees(text);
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
      const languages = ["mermaid", "tutor-chart", "tutor-tree", "tutor-tree-invalid", "tutor-matrix", "tutor-matrix-invalid"];
      const isDiagram = languages.includes(languageToken) || (streaming && languageToken.length > 0 && languages.some((name) => name.startsWith(languageToken)));
      if (isDiagram) {
        if (allowDiagrams) {
          const diagramSource = content.join("\n");
          const complete = index < lines.length;
          const rawDiagram = complete && languageToken === "mermaid" ? buildTutorFlowchart(diagramSource) : null;
          const duplicate = rawDiagram && !flowchartQualityIssue(rawDiagram) && trees.some((tree) => duplicatesTree(rawDiagram, tree));
          if (duplicate) continue;
          const issue: DiagramIssue | null = rawDiagram ? flowchartQualityIssue(rawDiagram, nearbyDiagramContext(lines, start))
            : languageToken === "tutor-tree-invalid" ? "invalid-tree"
            : languageToken === "tutor-matrix" || languageToken === "tutor-matrix-invalid" ? "invalid-matrix" : null;
          const diagram = issue ? null : rawDiagram;
          const chart = complete && languageToken === "tutor-chart" ? parseTutorChart(diagramSource) : null;
          const tree = complete && languageToken === "tutor-tree" ? parseTutorTree(diagramSource) : null;
          blocks.push(diagram ? <TutorDiagram key={start} diagram={diagram} /> : tree ? <TutorTreeGraphic key={start} tree={tree} /> : chart ? <TutorChartGraphic key={start} chart={chart} />
            : <UnavailableDiagram key={start} source={diagramSource} pending={!complete && streaming} issue={issue} />);
        }
      } else {
        blocks.push(<pre key={start} className="overflow-x-auto whitespace-pre rounded bg-slate-100 p-2"><code>{content.join("\n")}</code></pre>);
      }
      continue;
    }

    const table = parseTutorTable(lines, index, streaming);
    if (table) {
      blocks.push(<TutorTableView key={`table-${index}`} table={table} />);
      index = table.end;
      continue;
    }
    // Avoid flashing raw pipe syntax while a leading-pipe header and its
    // delimiter row are still arriving. Earlier prose remains visible.
    if (streaming && /^\s*\|/.test(line) && splitTableRow(line) &&
        (index === lines.length - 1 || (index + 1 === lines.length - 1 && /^[\s|:\-]*$/.test(lines[index + 1])))) {
      blocks.push(<div key={`table-pending-${index}`} role="status" className="my-3 text-xs text-slate-500">Preparing table…</div>);
      if (index + 1 < lines.length) index++;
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
