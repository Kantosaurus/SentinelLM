"use client";

import { useRef } from "react";
import { motion, useInView, useReducedMotion } from "motion/react";
import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

type Axis = {
  number: string;
  title: string;
  metrics: string;
  descriptor: string;
  score: number;
};

const AXES: Axis[] = [
  {
    number: "01",
    title: "Detection",
    metrics: "F1 · precision · recall · macro-F1 · per-category",
    descriptor:
      "Classifier quality across the 108-category attack taxonomy.",
    score: 0.72,
  },
  {
    number: "02",
    title: "Over-refusal",
    metrics: "FPR overall · per-source",
    descriptor:
      "False positives on benign traffic — the usability tax of a guardrail.",
    score: 0.65,
  },
  {
    number: "03",
    title: "Robustness",
    metrics: "HarmBench · encoding attacks · multi-turn",
    descriptor:
      "Resistance to adversarial perturbations the training set never saw.",
    score: 0.68,
  },
  {
    number: "04",
    title: "Dual-key compliance",
    metrics: "symbolic bypass · enforced-invariant",
    descriptor:
      "FSA guarantees that no neural failure mode can unilaterally ALLOW.",
    score: 0.95,
  },
  {
    number: "05",
    title: "Latency",
    metrics: "p50 · p95 · p99",
    descriptor:
      "Two-stage neural + FSA inference cost at real-time filtering throughput.",
    score: 0.45,
  },
];

const CENTER = 250;
const MAX_RADIUS = 180;
const LABEL_RADIUS = MAX_RADIUS * 1.12;

function vertexAngle(i: number): number {
  return -Math.PI / 2 + (i * 2 * Math.PI) / 5;
}

function polar(radius: number, angle: number): [number, number] {
  return [CENTER + radius * Math.cos(angle), CENTER + radius * Math.sin(angle)];
}

function pentagonPath(radius: number): string {
  const pts = Array.from({ length: 5 }, (_, i) => polar(radius, vertexAngle(i)));
  return (
    pts
      .map(([x, y], idx) => `${idx === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`)
      .join(" ") + " Z"
  );
}

const RING_PERCENTS = [0.25, 0.5, 0.75, 1];

function RadarChart({ reduced }: { reduced: boolean }) {
  const ref = useRef<SVGSVGElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.3 });

  const dataPts = AXES.map((axis, i) =>
    polar(MAX_RADIUS * axis.score, vertexAngle(i)),
  );
  const dataPathD =
    dataPts
      .map(([x, y], idx) => `${idx === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`)
      .join(" ") + " Z";

  const shouldAnimate = inView && !reduced;

  return (
    <motion.svg
      ref={ref}
      viewBox="0 0 500 500"
      className="h-auto w-full max-w-[520px]"
      role="img"
      aria-label="SentinelLM five-axis evaluation radar"
      initial={{ opacity: 0 }}
      animate={inView ? { opacity: 1 } : {}}
      transition={{ duration: 0.4 }}
    >
      {RING_PERCENTS.map((pct) => (
        <path
          key={pct}
          d={pentagonPath(MAX_RADIUS * pct)}
          fill="none"
          stroke="var(--border)"
          strokeWidth={1}
          strokeOpacity={0.5}
        />
      ))}

      {AXES.map((_, i) => {
        const [x, y] = polar(MAX_RADIUS, vertexAngle(i));
        return (
          <line
            key={i}
            x1={CENTER}
            y1={CENTER}
            x2={x}
            y2={y}
            stroke="var(--border)"
            strokeOpacity={0.3}
            strokeWidth={1}
          />
        );
      })}

      <motion.path
        d={dataPathD}
        fill="var(--primary)"
        stroke="var(--primary)"
        strokeWidth={2}
        strokeLinejoin="round"
        initial={
          reduced
            ? { pathLength: 1, fillOpacity: 0.2, opacity: 1 }
            : { pathLength: 0, fillOpacity: 0, opacity: 1 }
        }
        animate={
          shouldAnimate
            ? { pathLength: 1, fillOpacity: 0.2 }
            : reduced
              ? { pathLength: 1, fillOpacity: 0.2 }
              : {}
        }
        transition={{ duration: 1.2, delay: 0.3, ease: [0.25, 0.46, 0.45, 0.94] }}
      />

      {AXES.map((axis, i) => {
        const [x, y] = polar(MAX_RADIUS * axis.score, vertexAngle(i));
        return (
          <motion.circle
            key={`dot-${axis.title}`}
            cx={x}
            cy={y}
            r={4}
            fill="var(--primary)"
            initial={reduced ? { opacity: 1 } : { opacity: 0 }}
            animate={
              shouldAnimate ? { opacity: 1 } : reduced ? { opacity: 1 } : {}
            }
            transition={{ duration: 0.3, delay: 1.2 + i * 0.1 }}
          />
        );
      })}

      {AXES.map((axis, i) => {
        const angle = vertexAngle(i);
        const [lx, ly] = polar(LABEL_RADIUS, angle);
        const anchor =
          Math.abs(Math.cos(angle)) < 0.2
            ? "middle"
            : Math.cos(angle) > 0
              ? "start"
              : "end";
        const isTop = Math.sin(angle) < -0.5;
        const titleDy = isTop ? -6 : 14;
        const metricsDy = isTop ? -22 : 28;
        return (
          <g key={`label-${axis.title}`}>
            <text
              x={lx}
              y={ly + titleDy}
              textAnchor={anchor}
              className="fill-foreground font-heading text-xs font-medium"
            >
              {axis.title}
            </text>
            <text
              x={lx}
              y={ly + metricsDy}
              textAnchor={anchor}
              className="fill-muted-foreground font-mono"
              fontSize={9}
            >
              {axis.metrics}
            </text>
          </g>
        );
      })}
    </motion.svg>
  );
}

function AxisBar({ score, inView }: { score: number; inView: boolean }) {
  const reduced = useReducedMotion() ?? false;
  return (
    <div className="relative mt-3 h-1.5 w-full overflow-hidden rounded-full bg-border/60">
      <motion.div
        className="h-full origin-left rounded-full bg-primary"
        initial={reduced ? { scaleX: score } : { scaleX: 0 }}
        animate={inView || reduced ? { scaleX: score } : { scaleX: 0 }}
        transition={
          reduced
            ? { duration: 0 }
            : { duration: 0.9, ease: [0.25, 0.46, 0.45, 0.94], delay: 0.2 }
        }
      />
    </div>
  );
}

function AxisDescriptors() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.3 });

  return (
    <div ref={ref}>
      <StaggerContainer
        className="flex flex-col gap-6"
        delay={0.1}
        inView
      >
        {AXES.map((axis) => (
          <StaggerItem key={axis.title}>
            <div className="flex flex-col">
              <div className="flex items-baseline gap-3">
                <span className="font-mono text-xs tracking-wide text-muted-foreground">
                  {axis.number}
                </span>
                <h3 className="font-heading text-lg font-semibold text-foreground">
                  {axis.title}
                </h3>
                <span className="ml-auto font-mono text-xs text-muted-foreground">
                  {(axis.score * 100).toFixed(0)}%
                </span>
              </div>
              <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                {axis.descriptor}
              </p>
              <AxisBar score={axis.score} inView={inView} />
            </div>
          </StaggerItem>
        ))}
      </StaggerContainer>
    </div>
  );
}

export function EvaluationSection() {
  const reduced = useReducedMotion() ?? false;

  return (
    <section
      id="evaluation"
      className="relative flex min-h-screen w-full items-center"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-12 px-6 py-24 md:px-8 md:py-28">
        <div className="flex flex-col gap-4">
          <FadeIn inView>
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
              07 &middot; Evaluation
            </p>
          </FadeIn>
          <FadeIn delay={0.1} inView>
            <h2 className="max-w-3xl font-heading font-semibold tracking-tight text-4xl md:text-5xl">
              Five axes, not one.
            </h2>
          </FadeIn>
          <FadeIn delay={0.2} inView>
            <p className="max-w-3xl text-base leading-relaxed text-muted-foreground md:text-lg">
              F1 alone is insufficient for a security model. A classifier with
              perfect F1 that runs at 500&nbsp;ms per inference is unusable in a
              real-time filter; a model that blocks 15% of legitimate traffic
              will be disabled by users; a system that passes HarmBench but
              fails encoding attacks will be bypassed in production. SentinelLM
              is measured across five operational dimensions.
            </p>
          </FadeIn>
        </div>

        <div className="grid grid-cols-1 items-center gap-10 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] md:gap-16">
          <div className="flex items-center justify-center">
            <RadarChart reduced={reduced} />
          </div>
          <AxisDescriptors />
        </div>
      </div>
    </section>
  );
}
