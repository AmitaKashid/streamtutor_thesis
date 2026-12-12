import type { ReactNode } from "react";

// Render a deliberately small, safe subset suitable for streamed tutoring text.
// React escapes all source text; raw HTML is never interpreted.
function inline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|`[^`\n]+`)/g);
  return parts.map((part, i) => {
    if ((part.startsWith("**") && part.endsWith("**")) || (part.startsWith("__") && part.endsWith("__"))) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) return <code key={i} className="rounded bg-slate-100 px-1">{part.slice(1, -1)}</code>;
    return part;
  });
}

export function TutorMarkdown({ text }: { text: string }) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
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
