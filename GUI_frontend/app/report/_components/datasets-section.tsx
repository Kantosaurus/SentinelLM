"use client";

import { motion, useTransform, useReducedMotion, type MotionValue } from "motion/react";
import { PinnedSection } from "./pinned-section";
import { CountUp } from "./count-up";

type DatasetSource = {
  name: string;
  count: number;
  descriptor: string;
  pct: number;
  colorVar: "--chart-1" | "--chart-2" | "--chart-3";
};

const sources: DatasetSource[] = [
  { name: "PromptShield", count: 43425, descriptor: "Balanced malicious/benign \u00b7 Hendzh/PromptShield on HF", pct: 65, colorVar: "--chart-1" },
  { name: "Neuralchemy", count: 15900, descriptor: "Full config (6,270 in core) \u00b7 T1\u2013T31 attack taxonomy", pct: 25, colorVar: "--chart-2" },
  { name: "Hard Negatives", count: 4, descriptor: "Keyword-routed benign subcategories: security, code, academic, fiction", pct: 10, colorVar: "--chart-3" },
];

type SegmentProps = {
  progress: MotionValue<number>;
  pct: number;
  colorVar: DatasetSource["colorVar"];
  reduced: boolean;
};

function BarSegment({ progress, pct, colorVar, reduced }: SegmentProps) {
  const width = useTransform(
    progress,
    [0.1, 0.6],
    reduced ? [`${pct}%`, `${pct}%`] : ["0%", `${pct}%`],
  );
  return (
    <motion.div style={{ width, background: `var(${colorVar})` }} className="h-full" />
  );
}

function DatasetsPinned({ progress }: { progress: MotionValue<number> }) {
  const reduced = useReducedMotion() ?? false;
  const labelOpacity = useTransform(progress, [0.5, 0.75], reduced ? [1, 1] : [0, 1]);

  return (
    <div className="grid h-full w-full max-w-6xl mx-auto px-6 md:px-10 py-16 gap-10 items-center md:grid-cols-[1fr_1.4fr]">
      <div className="flex flex-col gap-6">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
          03 &middot; Datasets
        </p>
        <h2 className="font-heading font-semibold tracking-tight text-4xl md:text-5xl">
          Three sources, one schema.
        </h2>
        <p className="text-base leading-relaxed text-muted-foreground md:text-lg">
          Every example is cast into a uniform schema &mdash; content, label,
          category, source_dataset &mdash; and deduplicated with SHA-256. The
          combined corpus prioritises breadth of attack taxonomy over raw
          volume.
        </p>
      </div>

      <div className="flex flex-col gap-8">
        <div className="flex flex-col gap-3">
          <div className="flex h-16 w-full overflow-hidden rounded-xl border border-border bg-muted/30 md:h-20">
            {sources.map((s) => (
              <BarSegment
                key={s.name}
                progress={progress}
                pct={s.pct}
                colorVar={s.colorVar}
                reduced={reduced}
              />
            ))}
          </div>

          <motion.div
            style={{ opacity: labelOpacity }}
            className="flex w-full text-xs font-mono text-muted-foreground"
          >
            {sources.map((s) => (
              <div
                key={s.name}
                style={{ width: `${s.pct}%` }}
                className="flex items-baseline gap-2 pr-2"
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ background: `var(${s.colorVar})` }}
                />
                <span className="truncate">{s.name}</span>
              </div>
            ))}
          </motion.div>
        </div>

        <div className="grid grid-cols-3 gap-4">
          {sources.map((s) => (
            <div
              key={s.name}
              className="rounded-2xl border border-l-4 border-border bg-card p-4"
              style={{ borderLeftColor: `var(${s.colorVar})` }}
            >
              <p className="font-heading text-sm uppercase tracking-wide text-muted-foreground">
                {s.name}
              </p>
              <CountUp
                to={s.count}
                className="mt-2 block text-3xl font-bold text-primary md:text-4xl"
              />
              <p className="mt-2 text-xs text-muted-foreground">
                {s.descriptor}
              </p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function DatasetsSection() {
  return (
    <PinnedSection heightVh={120} id="datasets">
      {(progress) => <DatasetsPinned progress={progress} />}
    </PinnedSection>
  );
}
