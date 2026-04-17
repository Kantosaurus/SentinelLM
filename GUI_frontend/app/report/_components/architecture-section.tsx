"use client";

import { motion, useTransform, useReducedMotion, type MotionValue } from "motion/react";
import { PinnedSection } from "./pinned-section";
import { RevealPath } from "./reveal-path";

type Range = [number, number];

const ARROW_STROKE = "var(--muted-foreground)";

type ArrowProps = {
  d: string;
  end: [number, number];
  range: Range;
  progress: MotionValue<number>;
  reduced: boolean;
};

function Arrow({ d, end, range, progress, reduced }: ArrowProps) {
  const dotOpacity = useTransform(
    progress,
    [range[1] - 0.01, range[1]],
    reduced ? [1, 1] : [0, 1],
  );
  if (reduced) {
    return (
      <>
        <path
          d={d}
          stroke={ARROW_STROKE}
          strokeOpacity={0.7}
          strokeWidth={2}
          fill="none"
          strokeLinecap="round"
        />
        <circle cx={end[0]} cy={end[1]} r={3.5} fill={ARROW_STROKE} />
      </>
    );
  }
  return (
    <>
      <RevealPath
        d={d}
        progress={progress}
        range={range}
        stroke={ARROW_STROKE}
        strokeOpacity={0.7}
        strokeWidth={2}
        fill="none"
        strokeLinecap="round"
      />
      <motion.circle
        cx={end[0]}
        cy={end[1]}
        r={3.5}
        fill={ARROW_STROKE}
        style={{ opacity: dotOpacity }}
      />
    </>
  );
}

type OpacityRange = Range;

function useOpacity(
  progress: MotionValue<number>,
  range: OpacityRange,
  reduced: boolean,
): MotionValue<number> {
  return useTransform(progress, range, reduced ? [1, 1] : [0, 1]);
}

function ArchitecturePinned({ progress }: { progress: MotionValue<number> }) {
  const reduced = useReducedMotion() ?? false;

  const inputOpacity = useOpacity(progress, [0, 0.08], reduced);
  const neuralGroupOpacity = useOpacity(progress, [0.15, 0.22], reduced);
  const qwenOpacity = useOpacity(progress, [0.22, 0.28], reduced);
  const blueLoraOpacity = useOpacity(progress, [0.32, 0.38], reduced);
  const redLoraOpacity = useOpacity(progress, [0.36, 0.42], reduced);
  const fsaOpacity = useOpacity(progress, [0.48, 0.56], reduced);
  const andOpacity = useOpacity(progress, [0.68, 0.76], reduced);
  const andScale = useTransform(
    progress,
    [0.7, 0.76, 0.8],
    reduced ? [1, 1, 1] : [0.8, 1.1, 1],
  );
  const verdictOpacity = useOpacity(progress, [0.82, 0.9], reduced);
  const aspOpacity = useOpacity(progress, [0.9, 0.98], reduced);
  const quoteOpacity = useOpacity(progress, [0.85, 0.98], reduced);

  return (
    <div className="relative h-full w-full">
      <div className="mx-auto flex h-full w-full max-w-6xl flex-col justify-center gap-6 px-6 py-12 md:px-10 md:py-16">
        <div className="flex flex-col gap-3">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            06 &middot; Architecture
          </p>
          <h2 className="font-heading font-semibold tracking-tight text-4xl md:text-5xl">
            Two keys. One verdict.
          </h2>
          <p className="max-w-3xl text-base leading-relaxed text-muted-foreground md:text-lg">
            SentinelLM&apos;s dual-key design requires the neural pipeline and
            the deterministic finite-state automaton to independently agree.
            Neither alone can be compromised into ALLOW &mdash; if the neural
            path is jailbroken, the FSA still blocks; if the FSA is
            circumvented, the neural classifier still flags.
          </p>
        </div>

        <div className="relative flex items-center justify-center">
          <svg
            viewBox="0 0 1200 600"
            className="w-full max-h-[60vh] min-h-[320px]"
            role="img"
            aria-label="Dual-key neural-symbolic architecture diagram"
          >
            <defs>
              <linearGradient
                id="verdictGradient"
                x1="0"
                y1="0"
                x2="1"
                y2="0"
              >
                <stop offset="0%" stopColor="var(--chart-3)" stopOpacity={0.35} />
                <stop offset="50%" stopColor="var(--chart-3)" stopOpacity={0.15} />
                <stop offset="50%" stopColor="var(--destructive)" stopOpacity={0.15} />
                <stop offset="100%" stopColor="var(--destructive)" stopOpacity={0.35} />
              </linearGradient>
            </defs>
            <motion.g style={{ opacity: inputOpacity }}>
              <rect
                x={40}
                y={275}
                width={160}
                height={50}
                rx={25}
                fill="var(--card)"
                stroke="var(--border)"
                strokeWidth={1.5}
              />
              <text
                x={120}
                y={305}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={13}
                fill="var(--foreground)"
              >
                Input Prompt
              </text>
            </motion.g>

            <Arrow
              d="M 200 300 C 240 300, 260 300, 290 300"
              end={[290, 300]}
              range={[0.08, 0.15]}
              progress={progress}
              reduced={reduced}
            />

            <motion.g style={{ opacity: neuralGroupOpacity }}>
              <rect
                x={260}
                y={130}
                width={420}
                height={200}
                rx={20}
                fill="none"
                stroke="var(--chart-1)"
                strokeOpacity={0.5}
                strokeWidth={1}
                strokeDasharray="4 4"
              />
              <text
                x={278}
                y={120}
                fontFamily="var(--font-mono, monospace)"
                fontSize={11}
                fill="var(--chart-1)"
                letterSpacing={2}
              >
                NEURAL PIPELINE
              </text>
            </motion.g>

            <motion.g style={{ opacity: qwenOpacity }}>
              <rect
                x={290}
                y={165}
                width={150}
                height={50}
                rx={10}
                fill="var(--card)"
                stroke="var(--border)"
                strokeWidth={1.5}
              />
              <text
                x={365}
                y={188}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={12}
                fill="var(--foreground)"
              >
                Qwen2.5-7B
              </text>
              <text
                x={365}
                y={204}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={10}
                fill="var(--muted-foreground)"
              >
                base
              </text>
            </motion.g>

            <Arrow
              d="M 440 190 C 470 180, 485 180, 500 180"
              end={[500, 180]}
              range={[0.28, 0.34]}
              progress={progress}
              reduced={reduced}
            />
            <Arrow
              d="M 440 210 C 470 240, 485 270, 500 270"
              end={[500, 270]}
              range={[0.28, 0.34]}
              progress={progress}
              reduced={reduced}
            />

            <motion.g style={{ opacity: blueLoraOpacity }}>
              <rect
                x={500}
                y={155}
                width={150}
                height={50}
                rx={10}
                fill="var(--chart-1)"
                fillOpacity={0.15}
                stroke="var(--chart-1)"
                strokeWidth={1.5}
              />
              <text
                x={575}
                y={178}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={12}
                fill="var(--foreground)"
              >
                Blue LoRA
              </text>
              <text
                x={575}
                y={194}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={10}
                fill="var(--chart-1)"
              >
                defender
              </text>
            </motion.g>

            <motion.g style={{ opacity: redLoraOpacity }}>
              <rect
                x={500}
                y={245}
                width={150}
                height={50}
                rx={10}
                fill="var(--chart-4)"
                fillOpacity={0.15}
                stroke="var(--chart-4)"
                strokeWidth={1.5}
              />
              <text
                x={575}
                y={268}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={12}
                fill="var(--foreground)"
              >
                Red LoRA
              </text>
              <text
                x={575}
                y={284}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={10}
                fill="var(--chart-4)"
              >
                attacker
              </text>
            </motion.g>

            <Arrow
              d="M 200 300 C 230 380, 245 400, 260 400"
              end={[260, 400]}
              range={[0.42, 0.48]}
              progress={progress}
              reduced={reduced}
            />

            <motion.g style={{ opacity: fsaOpacity }}>
              <rect
                x={260}
                y={360}
                width={420}
                height={80}
                rx={20}
                fill="var(--chart-3)"
                fillOpacity={0.1}
                stroke="var(--chart-3)"
                strokeWidth={1.5}
              />
              <text
                x={470}
                y={395}
                textAnchor="middle"
                fontFamily="var(--font-heading, sans-serif)"
                fontSize={16}
                fontWeight={600}
                fill="var(--foreground)"
              >
                Symbolic FSA Layer
              </text>
              <text
                x={470}
                y={418}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={11}
                fill="var(--muted-foreground)"
                letterSpacing={1}
              >
                deterministic &middot; non-neural
              </text>
            </motion.g>

            <Arrow
              d="M 680 230 C 760 230, 820 275, 855 290"
              end={[855, 290]}
              range={[0.58, 0.66]}
              progress={progress}
              reduced={reduced}
            />
            <Arrow
              d="M 680 400 C 760 400, 820 325, 855 310"
              end={[855, 310]}
              range={[0.64, 0.72]}
              progress={progress}
              reduced={reduced}
            />

            <motion.g
              style={{
                opacity: andOpacity,
                scale: andScale,
                transformOrigin: "860px 300px",
                transformBox: "fill-box" as const,
              }}
            >
              <circle
                cx={860}
                cy={300}
                r={45}
                fill="var(--primary)"
                stroke="var(--primary)"
                strokeWidth={2}
              />
              <text
                x={860}
                y={306}
                textAnchor="middle"
                fontFamily="var(--font-heading, sans-serif)"
                fontSize={18}
                fontWeight={700}
                fill="var(--primary-foreground)"
                letterSpacing={2}
              >
                AND
              </text>
            </motion.g>

            <Arrow
              d="M 905 300 C 960 300, 1000 295, 1050 300"
              end={[1050, 300]}
              range={[0.78, 0.85]}
              progress={progress}
              reduced={reduced}
            />

            <motion.g style={{ opacity: verdictOpacity }}>
              <rect
                x={1050}
                y={275}
                width={140}
                height={50}
                rx={25}
                fill="url(#verdictGradient)"
                stroke="var(--foreground)"
                strokeOpacity={0.4}
                strokeWidth={1.5}
              />
              <text
                x={1082}
                y={305}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={12}
                fontWeight={600}
                fill="var(--chart-3)"
              >
                ALLOW
              </text>
              <text
                x={1120}
                y={305}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={12}
                fill="var(--muted-foreground)"
              >
                /
              </text>
              <text
                x={1158}
                y={305}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={12}
                fontWeight={600}
                fill="var(--destructive)"
              >
                BLOCK
              </text>
            </motion.g>

            <motion.g style={{ opacity: aspOpacity }}>
              <rect
                x={1050}
                y={360}
                width={140}
                height={40}
                rx={8}
                fill="var(--card)"
                stroke="var(--border)"
                strokeWidth={1}
              />
              <text
                x={1120}
                y={378}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={10}
                fill="var(--foreground)"
                letterSpacing={1}
              >
                ASP
              </text>
              <text
                x={1120}
                y={392}
                textAnchor="middle"
                fontFamily="var(--font-mono, monospace)"
                fontSize={9}
                fill="var(--muted-foreground)"
              >
                wire protocol
              </text>
            </motion.g>
          </svg>
        </div>

        <motion.div
          style={{ opacity: quoteOpacity }}
          className="mx-auto flex w-full max-w-4xl flex-col gap-4"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
              FSA rules:
            </span>
            {[
              "instruction_hierarchy",
              "lexical_veto",
              "monotonic_risk",
              "rate_anomaly",
              "surface_authority",
            ].map((rule) => (
              <span
                key={rule}
                className="rounded-full border border-border bg-muted/30 px-2.5 py-0.5 font-mono text-[10px] text-muted-foreground"
              >
                {rule}
              </span>
            ))}
          </div>
          <div className="rounded-3xl border border-primary/30 bg-primary/5 p-6 md:p-8">
            <p className="font-heading text-xl leading-relaxed text-foreground md:text-2xl">
              &ldquo;Both the neural pipeline and the deterministic FSA must
              independently agree for an ALLOW verdict.&rdquo;
            </p>
            <p className="mt-4 font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
              &mdash; Gap 1 &middot; Architectural differentiator vs LlamaGuard,
              WildGuard, ShieldGemma, NeMo Guard
            </p>
          </div>
        </motion.div>
      </div>
    </div>
  );
}

export function ArchitectureSection() {
  return (
    <PinnedSection heightVh={200} id="architecture">
      {(progress) => <ArchitecturePinned progress={progress} />}
    </PinnedSection>
  );
}
