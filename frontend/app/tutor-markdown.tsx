import { memo, type ReactNode } from "react";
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

export function TutorMarkdown({ text }: { text: string }) {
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
      blocks.push(<pre key={start} className="overflow-x-auto whitespace-pre rounded bg-slate-100 p-2"><code>{content.join("\n")}</code></pre>);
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
