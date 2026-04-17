"use client";

import { motion, useTransform, useReducedMotion, type MotionValue } from "motion/react";
import { IconChevronDown } from "@tabler/icons-react";
import { PinnedSection } from "./pinned-section";
import { CountUp } from "./count-up";
import { FadeIn } from "@/components/ui/fade-in";

function HeroPinned({ progress }: { progress: MotionValue<number> }) {
  const reduced = useReducedMotion();

  // Scroll-driven transforms; disabled values collapse to constants when reduced motion is on.
  const scale = useTransform(progress, [0, 1], reduced ? [1, 1] : [1, 0.8]);
  const opacity = useTransform(progress, [0, 0.6, 1], reduced ? [1, 1, 1] : [1, 0.9, 0]);
  const filter = useTransform(
    progress,
    [0, 1],
    reduced ? ["blur(0px)", "blur(0px)"] : ["blur(0px)", "blur(6px)"],
  );
  const subtitleY = useTransform(progress, [0, 1], reduced ? [0, 0] : [0, -40]);
  const cueOpacity = useTransform(progress, [0, 0.3], [1, 0]);

  return (
    <div className="relative grid h-full w-full grid-rows-[auto_1fr_auto] px-6 md:px-12 py-10 md:py-16">
      <div className="flex justify-center">
        <span className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
          SUTD 50.021 &middot; AI Project Report
        </span>
      </div>

      <div className="flex flex-col items-center justify-center gap-6 text-center">
        <motion.h1
          style={{ scale, opacity, filter }}
          className="bg-gradient-to-br from-foreground to-primary bg-clip-text font-heading font-semibold tracking-tight text-[clamp(3.5rem,12vw,9rem)] leading-[0.9] text-transparent"
        >
          SentinelLM
        </motion.h1>
        <motion.p
          style={{ y: subtitleY }}
          className="max-w-2xl text-lg text-muted-foreground md:text-xl"
        >
          A neural-symbolic guardrail for LLM-powered systems.
        </motion.p>
      </div>

      <motion.div
        style={{ opacity: cueOpacity }}
        className="flex flex-col items-center gap-3"
      >
        <span className="font-mono text-[10px] uppercase tracking-[0.3em] text-muted-foreground">
          Scroll
        </span>
        <motion.div
          animate={reduced ? undefined : { y: [0, 6, 0] }}
          transition={reduced ? undefined : { duration: 1.8, repeat: Infinity, ease: "easeInOut" }}
          className="flex h-10 w-10 items-center justify-center rounded-full border border-border text-muted-foreground"
        >
          <IconChevronDown className="h-4 w-4" aria-hidden />
        </motion.div>
      </motion.div>
    </div>
  );
}

function HeroTension() {
  return (
    <section className="relative flex min-h-screen w-full items-center justify-center px-6 md:px-8">
      <div className="mx-auto flex w-full max-w-4xl flex-col gap-6 text-center">
        <FadeIn delay={0.05}>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            The tension
          </p>
        </FadeIn>
        <FadeIn delay={0.15}>
          <h2 className="font-heading text-3xl leading-tight md:text-5xl">
            The dominant guardrail loses to TAP{" "}
            <CountUp to={84} suffix="%" className="font-bold text-primary" />{" "}
            of the time.
          </h2>
        </FadeIn>
        <FadeIn delay={0.3}>
          <p className="font-mono text-xs tracking-wide text-muted-foreground">
            TAP &mdash; Mehrotra et al., NeurIPS 2024
          </p>
        </FadeIn>
      </div>
    </section>
  );
}

export function HeroSection() {
  return (
    <>
      <PinnedSection heightVh={150} id="hero">
        {(progress) => <HeroPinned progress={progress} />}
      </PinnedSection>
      <HeroTension />
    </>
  );
}
