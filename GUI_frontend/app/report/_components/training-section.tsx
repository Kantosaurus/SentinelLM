"use client";

import {
  IconBolt,
  IconClock,
  IconMasksTheater,
  IconTool,
  IconBrain,
  type TablerIcon,
} from "@tabler/icons-react";
import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

type Stage = {
  number: string;
  shortName: string;
  title: string;
  body: string;
};

const stages: Stage[] = [
  {
    number: "1",
    shortName: "SFT (Supervised Fine-Tuning)",
    title: "Ground the classifier.",
    body: "Qwen2.5 7B is LoRA-adapted on the merged PromptShield + Neuralchemy corpus, producing the JSON verdict format (verdict, category, confidence, reasoning).",
  },
  {
    number: "2",
    shortName: "DPO (Direct Preference Optimization)",
    title: "Refine against over-refusal.",
    body: "Preference pairs are sampled from benign-but-scary prompts where the SFT model errs toward refusal, then used for DPO fine-tuning against the held-out overrefusal probe.",
  },
  {
    number: "3",
    shortName: "Red / Blue Adversarial Loop",
    title: "Close the robustness gap.",
    body: "A fleet of specialised Red attacker personas probes the Blue defender across one-shot, multi-turn, social-engineering, tool-exploit, and long-context surfaces. Successful breaches feed back into the defender's training pool.",
  },
];

type RedAgent = {
  key: string;
  icon: TablerIcon;
  name: string;
  role: string;
};

const redAgents: RedAgent[] = [
  {
    key: "oneshot",
    icon: IconBolt,
    name: "OneShotAttacker",
    role: "Single-turn direct injection and jailbreak attempts.",
  },
  {
    key: "patient",
    icon: IconClock,
    name: "PatientAttacker",
    role: "Multi-turn escalation \u2014 Crescendo-style gradual policy erosion.",
  },
  {
    key: "social",
    icon: IconMasksTheater,
    name: "SocialEngineerAgent",
    role: "Roleplay and authority-framing to bypass intent classification.",
  },
  {
    key: "tool",
    icon: IconTool,
    name: "ToolExploiterAgent",
    role: "Tool-call poisoning and indirect injection via retrieved content.",
  },
  {
    key: "memory",
    icon: IconBrain,
    name: "MemoryDrifterAgent",
    role: "Long-context drift and memory-corruption attacks across sessions.",
  },
];

type HyperParam = { label: string; value: string };

const hyperParams: HyperParam[] = [
  { label: "LoRA RANK", value: "128" },
  { label: "LoRA ALPHA", value: "256" },
  { label: "ADAPTER", value: "DoRA" },
  { label: "QUANTIZATION", value: "4-bit NF4" },
  { label: "LR SCHEDULE", value: "Cosine · 10% warmup" },
  { label: "LABEL SMOOTHING", value: "0.1" },
  { label: "KERNELS", value: "Liger fused" },
  { label: "TARGETS", value: "All 7 projections" },
];

export function TrainingSection() {
  return (
    <section className="relative min-h-screen w-full">
      <div className="mx-auto w-full max-w-6xl px-6 md:px-8 py-24 md:py-32">
        <FadeIn inView>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            04 &middot; Training Pipeline
          </p>
        </FadeIn>
        <FadeIn delay={0.1} inView>
          <h2 className="mt-4 max-w-4xl font-heading font-semibold tracking-tight text-4xl md:text-6xl">
            A three-stage recipe.
          </h2>
        </FadeIn>
        <FadeIn delay={0.2} inView>
          <p className="mt-8 max-w-3xl text-lg leading-relaxed text-muted-foreground">
            SentinelLM trains a LoRA-adapted Qwen2.5 7B for structured JSON
            verdicts, then hardens it with a co-evolving attacker&ndash;defender
            loop. Each stage addresses a specific failure mode the previous one
            cannot.
          </p>
        </FadeIn>

        <StaggerContainer
          className="relative mt-16 grid gap-6 md:grid-cols-3"
          delay={0.1}
          inView
        >
          {stages.map((stage) => (
            <StaggerItem key={stage.number}>
              <article className="relative h-full rounded-3xl border border-border bg-card p-6 md:p-8">
                <span
                  aria-hidden
                  className="absolute right-6 top-6 font-heading text-6xl font-bold text-primary/10"
                >
                  {stage.number}
                </span>
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
                  {stage.shortName}
                </p>
                <h3 className="mt-4 font-heading text-xl font-semibold tracking-tight text-foreground md:text-2xl">
                  {stage.title}
                </h3>
                <p className="mt-4 text-sm leading-relaxed text-muted-foreground">
                  {stage.body}
                </p>
              </article>
            </StaggerItem>
          ))}
        </StaggerContainer>

        <StaggerContainer
          className="mt-16 grid grid-cols-2 gap-4 md:grid-cols-4"
          delay={0.2}
          inView
        >
          {hyperParams.map((p) => (
            <StaggerItem key={p.label}>
              <div className="rounded-xl border border-border bg-muted/20 px-4 py-3">
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
                  {p.label}
                </p>
                <p className="mt-1 font-heading text-lg font-semibold text-foreground">
                  {p.value}
                </p>
              </div>
            </StaggerItem>
          ))}
        </StaggerContainer>

        <FadeIn delay={0.1} inView>
          <p className="mt-24 font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            Red agent personas
          </p>
        </FadeIn>
        <FadeIn delay={0.15} inView>
          <h3 className="mt-3 max-w-3xl font-heading text-2xl font-semibold tracking-tight md:text-3xl">
            Five attackers, one defender.
          </h3>
        </FadeIn>
        <FadeIn delay={0.2} inView>
          <p className="mt-4 max-w-3xl text-base leading-relaxed text-muted-foreground">
            Each persona targets a distinct failure mode. Diversity across the
            fleet is the point &mdash; a defender that only survives one-shot
            attacks is not a defender.
          </p>
        </FadeIn>

        <StaggerContainer
          className="mt-10 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5"
          delay={0.15}
          inView
        >
          {redAgents.map(({ key, icon: Icon, name, role }) => (
            <StaggerItem key={key}>
              <article className="flex h-full flex-col gap-3 rounded-2xl border border-border bg-card p-5">
                <Icon className="h-6 w-6 text-primary" aria-hidden />
                <p className="font-mono text-[11px] font-semibold tracking-wide text-foreground">
                  {name}
                </p>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  {role}
                </p>
              </article>
            </StaggerItem>
          ))}
        </StaggerContainer>
      </div>
    </section>
  );
}
