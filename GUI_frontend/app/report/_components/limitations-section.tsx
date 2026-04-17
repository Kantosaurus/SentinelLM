"use client";

import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

type Limitation = {
  label: string;
  body: string;
};

const limitations: Limitation[] = [
  {
    label: "Multimodal & multilingual coverage",
    body: "LlamaGuard 4 handles text and images natively; ShieldGemma 2 moderates image content; LlamaGuard 3 supports 8 languages. Both of our training datasets (Hendzh/PromptShield and Neuralchemy) are English-only text — a material gap as multimodal and multilingual attacks become standard vectors.",
  },
  {
    label: "Training data scale",
    body: "WildGuardMix contains 92K labeled examples across 13 risk categories. Aegis 2.0 uses 33K multi-LLM-jury annotations. The combined size of PromptShield and Prompt-Injection is smaller than these purpose-built safety datasets.",
  },
];

export function LimitationsSection() {
  return (
    <section className="relative w-full">
      <div className="mx-auto w-full max-w-6xl px-6 md:px-8 py-24 md:py-28">
        <FadeIn>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            10 &middot; Where we fall short
          </p>
        </FadeIn>
        <FadeIn delay={0.1}>
          <h2 className="mt-4 max-w-3xl font-heading font-semibold tracking-tight text-4xl md:text-5xl">
            We&apos;re honest about the gaps.
          </h2>
        </FadeIn>
        <FadeIn delay={0.2}>
          <p className="mt-6 max-w-3xl text-lg leading-relaxed text-muted-foreground">
            SentinelLM does not yet match existing systems on two axes.
          </p>
        </FadeIn>

        <StaggerContainer
          className="mt-14 flex flex-col divide-y divide-border border-y border-border"
          delay={0.1}
          inView
        >
          {limitations.map((item) => (
            <StaggerItem key={item.label}>
              <div className="grid grid-cols-1 gap-6 py-8 md:grid-cols-[minmax(0,18rem)_1fr] md:gap-12 md:py-10">
                <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
                  {item.label}
                </p>
                <p className="text-base leading-relaxed text-foreground md:text-lg">
                  {item.body}
                </p>
              </div>
            </StaggerItem>
          ))}
        </StaggerContainer>
      </div>
    </section>
  );
}
