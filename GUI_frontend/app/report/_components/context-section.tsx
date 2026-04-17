"use client";

import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

type Failure = {
  number: string;
  title: string;
  body: string;
};

const failures: Failure[] = [
  {
    number: "1",
    title: "Reactive by design",
    body: "Current defenses train on known attack patterns, leaving them exposed when adversaries evolve faster than static datasets.",
  },
  {
    number: "2",
    title: "Rules that break under pressure",
    body: "Rule-based and regex filters break against adversarial inputs that look harmless character-by-character.",
  },
  {
    number: "3",
    title: "Safety as a single layer",
    body: "Modern multi-agent and RAG systems leak risk at many points, not just the model's input layer — single-layer safety is insufficient.",
  },
];

export function ContextSection() {
  return (
    <section className="relative min-h-screen w-full">
      <div className="mx-auto w-full max-w-6xl px-6 md:px-8 py-24 md:py-32">
        <FadeIn>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            01 &middot; The problem
          </p>
        </FadeIn>
        <FadeIn delay={0.1}>
          <h2 className="mt-4 max-w-4xl font-heading font-semibold tracking-tight text-4xl md:text-6xl">
            The attack surface has expanded.
          </h2>
        </FadeIn>
        <FadeIn delay={0.2}>
          <p className="mt-8 max-w-3xl text-lg leading-relaxed text-muted-foreground">
            LLMs are now embedded in customer support, code generation, medical
            assistants, and autonomous agents. As the surface area grows,
            prompt injection and jailbreaking have become the two most serious
            threats &mdash; easy to execute, increasingly common in practice,
            and especially concerning as more organizations adopt LLM-powered
            tools.
          </p>
        </FadeIn>

        <StaggerContainer
          className="mt-16 grid grid-cols-1 gap-6 md:grid-cols-3"
          delay={0.15}
          inView
        >
          {failures.map((failure) => (
            <StaggerItem key={failure.number}>
              <article className="group flex h-full flex-col gap-4 rounded-2xl border border-border bg-card p-6 transition-colors hover:border-primary/40">
                <span className="font-heading text-5xl text-primary">
                  {failure.number}
                </span>
                <h3 className="font-heading text-xl font-semibold tracking-tight text-foreground">
                  {failure.title}
                </h3>
                <p className="text-sm leading-relaxed text-muted-foreground">
                  {failure.body}
                </p>
              </article>
            </StaggerItem>
          ))}
        </StaggerContainer>
      </div>
    </section>
  );
}
