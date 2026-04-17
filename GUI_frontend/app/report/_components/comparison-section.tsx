"use client";

import {
  motion,
  useTransform,
  useReducedMotion,
  type MotionValue,
} from "motion/react";
import { PinnedSection } from "./pinned-section";

const SYSTEMS = [
  "LlamaGuard 4",
  "WildGuard",
  "Granite Guardian",
  "ShieldGemma 9B",
  "NeMo Guard",
  "Aegis 2.0",
  "LLM Guard",
  "R\u00b2-Guard",
  "Trylock",
  "SentinelLM",
] as const;

const SENTINEL_INDEX = SYSTEMS.length - 1;

type Row = {
  label: string;
  cells: readonly string[];
  emphasizeSentinel?: boolean;
};

const ROWS: readonly Row[] = [
  {
    label: "Architecture",
    emphasizeSentinel: true,
    cells: [
      "Neural classifier",
      "Neural classifier",
      "Neural classifier",
      "Neural classifier",
      "Symbolic + neural orchestration",
      "Neural ensemble",
      "Rule + ML hybrid",
      "Neural + PGM hybrid",
      "Multi-layer defence",
      "Dual-key neural-symbolic",
    ],
  },
  {
    label: "Parameters",
    cells: [
      "12B",
      "7B",
      "2B\u20138B",
      "9B",
      "Framework (any LLM)",
      "8B",
      "<1B each",
      "LlamaGuard + PGM",
      "Multiple layers",
      "8B + FSA",
    ],
  },
  {
    label: "Agentic coverage",
    cells: [
      "Partial",
      "Low",
      "Partial \u2192 strong",
      "Low",
      "Strong",
      "Low \u2192 partial",
      "Strong",
      "Low",
      "Partial",
      "Partial",
    ],
  },
  {
    label: "Self-ref vulnerability",
    cells: [
      "Residual",
      "Partial (self-monitoring)",
      "Limited",
      "Prompt-structure dependent",
      "Low (rule-based)",
      "Residual ensemble gaps",
      "Low (static rules)",
      "Moderate",
      "Moderate",
      "Partially mitigated (dual-key)",
    ],
  },
  {
    label: "Adversarial training",
    emphasizeSentinel: true,
    cells: [
      "Yes (red-team data)",
      "Yes (adversarial + jailbreak)",
      "Partial",
      "Partial (safety-focused)",
      "Partial (programmable)",
      "Yes (trained on adversarial)",
      "No (rule/regex)",
      "Yes (tested vs SOTA)",
      "\u2014",
      "Yes (co-evolving self-play)",
    ],
  },
  {
    label: "Formal guarantees",
    emphasizeSentinel: true,
    cells: [
      "No",
      "No",
      "No",
      "No",
      "Partial (rule enforcement)",
      "No",
      "No",
      "Partial (probabilistic PGM)",
      "\u2014",
      "Partial (FSA deterministic)",
    ],
  },
  {
    label: "Attack taxonomy",
    emphasizeSentinel: true,
    cells: [
      "Yes (MLCommons)",
      "Partial (harm/jailbreak)",
      "Yes (IBM risk)",
      "Yes (Google policy)",
      "Partial (via Colang DSL)",
      "Yes (AEGIS)",
      "Partial (OWASP)",
      "Yes (safety cat.)",
      "\u2014",
      "Yes (108-category unified)",
    ],
  },
  {
    label: "Community benchmark",
    cells: [
      "Yes (ToxicChat, WildGuardMix, Aegis)",
      "Yes (own)",
      "Yes (major benchmarks)",
      "Yes (OpenAI Mod, WildGuard)",
      "Yes (NeMo eval)",
      "Yes (Aegis 1.0/2.0)",
      "Partial",
      "Yes (ICLR 2025)",
      "Yes (ToxicChat, TwinSafety)",
      "Pending (HarmBench, ToxicChat, WildGuardTest, XSTest)",
    ],
  },
  {
    label: "Multimodal",
    cells: [
      "Yes (text + images)",
      "No (text only)",
      "No (text only)",
      "Yes (image moderation)",
      "Partial (via multimodal rails)",
      "No (text only)",
      "No (text only)",
      "No (text only)",
      "\u2014",
      "No (text only)",
    ],
  },
  {
    label: "Multilingual",
    cells: [
      "Partial (degrades non-English)",
      "No (primarily English)",
      "Partial",
      "Partial",
      "Yes (multilingual rails)",
      "No",
      "Partial",
      "No",
      "\u2014",
      "No (English only)",
    ],
  },
  {
    label: "Attacker model",
    cells: [
      "No explicit model",
      "No",
      "No",
      "No",
      "No",
      "No",
      "No",
      "Partial (jailbreak stress-tested)",
      "\u2014",
      "Partial (jailbreak stress)",
    ],
  },
  {
    label: "Open source",
    cells: [
      "Yes (Meta PurpleLlama)",
      "Yes (Allen AI)",
      "Yes (IBM HF)",
      "Yes (Google)",
      "Yes (NVIDIA GitHub)",
      "Partial (dataset open, model varies)",
      "Yes (Protect AI)",
      "Yes (kangmintong GH)",
      "\u2014",
      "Yes (planned)",
    ],
  },
  {
    label: "Published benchmarks",
    cells: [
      "Yes",
      "Yes",
      "Yes",
      "Yes",
      "Yes",
      "Yes",
      "Partial",
      "Yes (ICLR 2025 paper)",
      "\u2014",
      "Pending",
    ],
  },
];

function useColumnOpacities(
  progress: MotionValue<number>,
  reduced: boolean,
): MotionValue<number>[] {
  const range = (i: number): [number, number] => {
    const start = 0.1 + i * 0.06;
    return [start, start + 0.05];
  };
  const out = reduced ? [1, 1] : [0, 1];
  // Unrolled to keep hook call count fixed.
  const o0 = useTransform(progress, range(0), out);
  const o1 = useTransform(progress, range(1), out);
  const o2 = useTransform(progress, range(2), out);
  const o3 = useTransform(progress, range(3), out);
  const o4 = useTransform(progress, range(4), out);
  const o5 = useTransform(progress, range(5), out);
  const o6 = useTransform(progress, range(6), out);
  const o7 = useTransform(progress, range(7), out);
  const o8 = useTransform(progress, range(8), out);
  const o9 = useTransform(progress, range(9), out);
  return [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9];
}

type DataCellProps = {
  columnIndex: number;
  opacity: MotionValue<number>;
  value: string;
  isLastRow: boolean;
  emphasize: boolean;
};

function DataCell({
  columnIndex,
  opacity,
  value,
  isLastRow,
  emphasize,
}: DataCellProps) {
  const isSentinel = columnIndex === SENTINEL_INDEX;

  const base = "px-3 py-2 align-top text-xs md:text-sm border-b border-border";
  const tone =
    isSentinel && emphasize
      ? "font-semibold text-foreground"
      : isSentinel
        ? "text-foreground"
        : "text-muted-foreground";
  const sentinelBg = isSentinel
    ? `bg-primary/5 border-x border-primary/20 ${isLastRow ? "rounded-b-md" : ""}`
    : "";

  return (
    <motion.td
      style={{ opacity }}
      className={`${base} ${tone} ${sentinelBg}`.trim()}
    >
      {value}
    </motion.td>
  );
}

function HeaderCell({
  system,
  index,
  opacity,
}: {
  system: string;
  index: number;
  opacity: MotionValue<number>;
}) {
  const isSentinel = index === SENTINEL_INDEX;
  return (
    <motion.th
      scope="col"
      style={{ opacity }}
      className={
        isSentinel
          ? "rounded-t-md bg-primary px-3 py-3 text-left font-mono text-xs uppercase tracking-wide text-primary-foreground"
          : "px-3 py-3 text-left font-mono text-xs uppercase tracking-wide text-muted-foreground"
      }
    >
      {system}
    </motion.th>
  );
}

function ComparisonPinned({ progress }: { progress: MotionValue<number> }) {
  const reduced = useReducedMotion() ?? false;
  const headerOpacity = useTransform(
    progress,
    [0, 0.08],
    reduced ? [1, 1] : [0, 1],
  );
  const columnOpacities = useColumnOpacities(progress, reduced);

  return (
    <div className="relative flex h-full w-full flex-col">
      <div className="mx-auto flex h-full w-full max-w-7xl flex-col gap-6 px-6 py-10 md:px-10 md:py-14">
        <div className="flex flex-col gap-3">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            07b &middot; State of the art
          </p>
          <h2 className="font-heading font-semibold tracking-tight text-4xl md:text-5xl">
            Ten systems. Thirteen dimensions.
          </h2>
          <p className="max-w-3xl text-base leading-relaxed text-muted-foreground md:text-lg">
            Every major guardrail from LlamaGuard&nbsp;4 (Meta, 2025) to the
            academic R&sup2;-Guard (ICLR 2025), measured against SentinelLM on
            the operational axes that matter.
          </p>
        </div>

        <div className="relative flex-1 overflow-x-auto">
          <table
            className="w-full border-separate border-spacing-0"
            style={{ minWidth: "1200px" }}
          >
            <thead>
              <tr>
                <motion.th
                  scope="col"
                  style={{ opacity: headerOpacity }}
                  className="sticky left-0 z-10 bg-background px-3 py-3 text-left font-mono text-xs uppercase tracking-wide text-muted-foreground"
                >
                  Dimension
                </motion.th>
                {SYSTEMS.map((system, i) => (
                  <HeaderCell
                    key={system}
                    system={system}
                    index={i}
                    opacity={columnOpacities[i]}
                  />
                ))}
              </tr>
            </thead>
            <tbody>
              {ROWS.map((row, rowIndex) => {
                const isLastRow = rowIndex === ROWS.length - 1;
                return (
                  <tr key={row.label}>
                    <th
                      scope="row"
                      className="sticky left-0 z-10 border-b border-border bg-background px-3 py-2 text-left align-top font-heading text-sm font-semibold text-foreground"
                    >
                      {row.label}
                    </th>
                    {row.cells.map((value, columnIndex) => (
                      <DataCell
                        key={`${row.label}-${SYSTEMS[columnIndex]}`}
                        columnIndex={columnIndex}
                        opacity={columnOpacities[columnIndex]}
                        value={value}
                        isLastRow={isLastRow}
                        emphasize={row.emphasizeSentinel ?? false}
                      />
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function ComparisonSection() {
  return (
    <PinnedSection heightVh={150} id="comparison">
      {(progress) => <ComparisonPinned progress={progress} />}
    </PinnedSection>
  );
}
