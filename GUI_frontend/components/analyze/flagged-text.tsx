import { useMemo } from "react";
import type { LayerResult } from "@/lib/types";

function escapeRegex(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function FlaggedText({ content, layers }: { content: string; layers: LayerResult[] }) {
  const matches = useMemo(() => {
    const texts = new Set<string>();
    for (const layer of layers) {
      for (const flag of layer.flags) {
        if (flag.matched_text) texts.add(flag.matched_text);
      }
    }
    return Array.from(texts);
  }, [layers]);

  if (matches.length === 0) return null;

  const pattern = matches.map(escapeRegex).join("|");
  const regex = new RegExp(`(${pattern})`, "gi");
  const parts = content.split(regex);

  return (
    <div className="mb-4 rounded-lg border bg-white p-3 text-sm text-neutral-600 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-300">
      {parts.map((part, i) =>
        regex.test(part) ? (
          <mark key={i} className="rounded-sm bg-amber-100 px-0.5 text-amber-800 dark:bg-amber-900 dark:text-amber-200">
            {part}
          </mark>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </div>
  );
}
