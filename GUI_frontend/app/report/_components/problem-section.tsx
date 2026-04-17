"use client";

import { FadeIn } from "@/components/ui/fade-in";

export function ProblemSection() {
  return (
    <section className="relative min-h-screen w-full">
      <div className="mx-auto grid w-full max-w-6xl gap-12 px-6 md:px-8 py-24 md:py-32 md:grid-cols-[1.1fr_1fr] md:items-center">
        <FadeIn delay={0} direction="up" inView>
          <div className="flex flex-col gap-6">
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
              02 &middot; Detection is harder than it looks
            </p>
            <h2 className="font-heading font-semibold tracking-tight text-4xl md:text-5xl">
              Single-layer defenses fail when the model becomes an agent.
            </h2>
            <div className="flex flex-col gap-5 text-lg leading-relaxed text-muted-foreground">
              <p>
                Most existing solutions assume that security can be handled
                with a single defense layer by training the model to refuse
                harmful requests. That assumption starts to fail once the
                model is used as an agent.
              </p>
              <p>
                When an LLM is browsing the web, querying databases, or
                interacting with other models, the threat no longer comes only
                from a malicious user typing at a chat interface. It can come
                from any untrusted content the model encounters &mdash;
                blurring the boundary between trusted instructions and harmful
                input.
              </p>
              <p>
                Attacks are often disguised as normal content. A prompt
                injection can look like legitimate retrieved information; a
                jailbreak can appear as a harmless hypothetical, a creative
                writing prompt, or a conversation that only becomes dangerous
                after several turns.
              </p>
            </div>
          </div>
        </FadeIn>

        <FadeIn delay={0.15} direction="up" inView>
          <figure className="rounded-3xl border border-primary/30 bg-primary/5 p-8 md:p-10">
            <figcaption className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
              The fundamental question
            </figcaption>
            <blockquote className="mt-6 font-heading text-2xl italic leading-snug text-foreground md:text-3xl">
              &ldquo;How can we build a security layer for LLM-powered systems
              that accurately detects and classifies adversarial inputs with
              sufficient precision to remain deployable in real-world
              production environments, while remaining robust against novel
              and adaptive attack strategies that evolve faster than static
              defences can track?&rdquo;
            </blockquote>
            <p className="mt-6 font-mono text-xs tracking-wide text-muted-foreground">
              &mdash; SentinelLM, Problem Statement
            </p>
          </figure>
        </FadeIn>
      </div>
    </section>
  );
}
