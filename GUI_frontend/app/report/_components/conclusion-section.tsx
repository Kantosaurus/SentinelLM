"use client";

import {
  IconShieldCheck,
  IconCategory2,
  IconKey,
  type TablerIcon,
} from "@tabler/icons-react";
import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

type Contribution = {
  icon: TablerIcon;
  title: string;
  body: string;
};

const contributions: Contribution[] = [
  {
    icon: IconShieldCheck,
    title: "Dual-key consensus with FSA",
    body: "Neural and symbolic verdicts must independently agree to ALLOW. Neural-only systems structurally cannot guarantee this.",
  },
  {
    icon: IconCategory2,
    title: "36-category unified taxonomy",
    body: "Bridges traditional LLM attacks (T1\u2013T31) and agentic surfaces (tool manipulation, RAG poisoning, cross-agent) with explicit benign subcategories. Addresses OWASP fragmentation.",
  },
  {
    icon: IconKey,
    title: "Signed ASP wire protocol",
    body: "A canonical, signable inter-component message format. Fills a genuine standardization void as AI systems become multi-component.",
  },
];

export function ConclusionSection() {
  return (
    <section className="relative min-h-screen w-full">
      <div className="mx-auto w-full max-w-6xl px-6 md:px-8 py-24 md:py-32">
        <FadeIn inView>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            11 &middot; The thesis
          </p>
        </FadeIn>
        <FadeIn delay={0.1} inView>
          <h2 className="mt-4 max-w-4xl font-heading font-semibold tracking-tight text-4xl md:text-6xl">
            Architecturally sound. Empirically unproven.
          </h2>
        </FadeIn>
        <FadeIn delay={0.2} inView>
          <p className="mt-8 max-w-3xl text-lg leading-relaxed text-muted-foreground">
            SentinelLM&apos;s core insight is that a deterministic symbolic
            verifier operating in consensus with a neural classifier provides
            fundamentally stronger safety guarantees than either approach
            alone. The non-neural FSA layer supplies an irreducible safety
            floor immune to gradient-based attacks and prompt injection. But
            the architectural claim is only as strong as its benchmarks
            &mdash; and those are the next thing we owe.
          </p>
        </FadeIn>

        <StaggerContainer
          className="mt-16 grid grid-cols-1 gap-6 md:grid-cols-3"
          delay={0.15}
          inView
        >
          {contributions.map(({ icon: Icon, title, body }) => (
            <StaggerItem key={title}>
              <article className="flex h-full flex-col gap-4 rounded-2xl border border-border bg-card p-6">
                <Icon className="h-8 w-8 text-primary" aria-hidden />
                <h3 className="font-heading text-xl font-semibold tracking-tight text-foreground">
                  {title}
                </h3>
                <p className="text-sm leading-relaxed text-muted-foreground">
                  {body}
                </p>
              </article>
            </StaggerItem>
          ))}
        </StaggerContainer>
      </div>
    </section>
  );
}
