"use client";

import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";
import { CountUp } from "./count-up";

type GapCardProps = {
  number: string;
  title: string;
  paragraphs: readonly string[];
  delay?: number;
};

function GapCard({ number, title, paragraphs, delay = 0 }: GapCardProps) {
  return (
    <FadeIn inView delay={delay}>
      <article className="relative overflow-hidden rounded-3xl border border-border bg-card p-8 md:p-12">
        <span
          aria-hidden
          className="pointer-events-none absolute -right-2 -top-6 font-heading text-[8rem] font-bold leading-none text-primary/15 md:text-[12rem]"
        >
          {number}
        </span>
        <div className="relative">
          <h3 className="mb-4 font-heading text-2xl font-semibold tracking-tight text-foreground md:text-3xl">
            {title}
          </h3>
          <div className="space-y-4 text-lg leading-relaxed text-muted-foreground">
            {paragraphs.map((p, i) => (
              <p key={i}>{p}</p>
            ))}
          </div>
        </div>
      </article>
    </FadeIn>
  );
}

type Stat = {
  key: string;
  to: number;
  label: string;
  suffix?: string;
  format?: (n: number) => string;
};

const formatK = (n: number) => n.toLocaleString();
const formatFixed1 = (n: number) => n.toFixed(1);

const bandOne: readonly Stat[] = [
  {
    key: "wildteaming",
    to: 105000,
    format: formatK,
    label:
      "WildTeaming jailbreak tactics mined from in-the-wild interactions",
  },
  {
    key: "clusters",
    to: 5700,
    label: "Unique tactic clusters identified",
  },
  {
    key: "injection",
    to: 90,
    suffix: "%",
    label: "Indirect prompt injection success rate (OWASP #1)",
  },
];

const bandTwo: readonly Stat[] = [
  {
    key: "taxonomy",
    to: 36,
    label:
      "Unified attack taxonomy (T1\u2013T31 + benign subcategories) bridging LLM and agentic surfaces",
  },
  {
    key: "qwen3guard",
    to: 57.2,
    suffix: "%",
    format: formatFixed1,
    label:
      "Qwen3Guard generalization drop — why benchmarks without architectural guarantees matter",
  },
];

function StatItem({ stat }: { stat: Stat }) {
  return (
    <div className="flex flex-col gap-3">
      <CountUp
        to={stat.to}
        format={stat.format}
        suffix={stat.suffix}
        className="font-heading text-6xl font-bold text-primary md:text-7xl"
      />
      <p className="max-w-[16rem] text-sm leading-relaxed text-muted-foreground">
        {stat.label}
      </p>
    </div>
  );
}

export function GapsSection() {
  return (
    <section id="gaps" className="relative min-h-screen w-full">
      <div className="mx-auto w-full max-w-6xl space-y-16 px-6 py-24 md:px-10 md:py-32">
        <div className="flex flex-col gap-4">
          <FadeIn inView>
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
              09 &middot; The two gaps
            </p>
          </FadeIn>
          <FadeIn inView delay={0.1}>
            <h2 className="max-w-4xl font-heading text-4xl font-semibold tracking-tight md:text-5xl">
              Two gaps no existing system fills.
            </h2>
          </FadeIn>
          <FadeIn inView delay={0.2}>
            <p className="max-w-3xl text-lg leading-relaxed text-muted-foreground">
              Every existing guardrail either gives up formal safety for
              practical accuracy, or reports benchmark numbers without
              distinguishing which properties are architecturally guaranteed vs
              only empirically tested. SentinelLM addresses both.
            </p>
          </FadeIn>
        </div>

        <GapCard
          number="01"
          title="No consensus-based neural-symbolic architecture"
          paragraphs={[
            "Every major guardrail (LlamaGuard 4, WildGuard, ShieldGemma, Aegis) is purely neural, leaving them vulnerable to adversarial attacks that exploit gradient-accessible decision boundaries. NeMo Guardrails uses Colang for symbolic flow control but depends on LLM calls for intent mapping, making it probabilistic.",
            "SentinelLM's requirement that both the neural pipeline and the deterministic FSA must independently agree for an ALLOW verdict is architecturally novel. The FSA layer is non-neural and therefore immune to prompt injection, adversarial suffixes, and gradient-based attacks.",
          ]}
        />

        <StaggerContainer
          className="grid grid-cols-1 gap-8 md:grid-cols-3"
          delay={0.1}
          inView
        >
          {bandOne.map((stat) => (
            <StaggerItem key={stat.key}>
              <StatItem stat={stat} />
            </StaggerItem>
          ))}
        </StaggerContainer>

        <GapCard
          number="02"
          title="No guardrail distinguishes enforced from tested properties"
          delay={0.1}
          paragraphs={[
            "Existing systems report benchmark accuracy without distinguishing which safety properties are architecturally guaranteed vs only empirically validated. SentinelLM's explicit distinction between enforced invariants (guaranteed by the FSA's deterministic structure) and tested invariants (validated by benchmarks but not architecturally guaranteed) provides intellectual honesty absent from the literature.",
            "This mirrors the verified/validated distinction in safety-critical systems engineering.",
          ]}
        />

        <StaggerContainer
          className="grid grid-cols-1 gap-8 md:grid-cols-2"
          delay={0.1}
          inView
        >
          {bandTwo.map((stat) => (
            <StaggerItem key={stat.key}>
              <StatItem stat={stat} />
            </StaggerItem>
          ))}
        </StaggerContainer>
      </div>
    </section>
  );
}
