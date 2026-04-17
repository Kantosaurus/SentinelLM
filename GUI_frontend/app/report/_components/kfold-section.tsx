"use client";

import { motion, useReducedMotion } from "motion/react";
import { FadeIn } from "@/components/ui/fade-in";

type Fold = {
  n: number;
  colorVar: string;
};

const folds: Fold[] = [
  { n: 1, colorVar: "--chart-1" },
  { n: 2, colorVar: "--chart-2" },
  { n: 3, colorVar: "--chart-3" },
  { n: 4, colorVar: "--chart-4" },
  { n: 5, colorVar: "--chart-5" },
];

export function KFoldSection() {
  const reduced = useReducedMotion() ?? false;
  return (
    <section className="relative min-h-screen w-full">
      <div className="mx-auto w-full max-w-6xl px-6 md:px-8 py-24 md:py-32">
        <FadeIn inView>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            05 &middot; K-Fold Validation
          </p>
        </FadeIn>
        <FadeIn delay={0.1} inView>
          <h2 className="mt-4 max-w-4xl font-heading font-semibold tracking-tight text-4xl md:text-6xl">
            Five folds, one composite score.
          </h2>
        </FadeIn>
        <FadeIn delay={0.2} inView>
          <p className="mt-8 max-w-3xl text-lg leading-relaxed text-muted-foreground">
            A single train/validation split masks rare-category failure.
            Stratified 5-fold cross-validation over the 36 taxonomy classes
            ensures every fold contains proportional coverage of every attack
            type &mdash; including the long tail of tool-manipulation,
            RAG-poisoning, memory-corruption and cross-agent attacks.
          </p>
        </FadeIn>

        <div className="mt-16 grid items-center gap-10 md:grid-cols-2">
          <FadeIn inView>
            <div className="flex max-w-md flex-col gap-3">
              {folds.map((fold) => (
                <div key={fold.n} className="flex items-center gap-4">
                  <span className="w-16 font-mono text-xs text-muted-foreground">
                    FOLD {fold.n}
                  </span>
                  <div className="h-8 flex-1 overflow-hidden rounded bg-muted/30">
                    <motion.div
                      initial={reduced ? { scaleX: 1 } : { scaleX: 0 }}
                      whileInView={{ scaleX: 1 }}
                      viewport={{ once: true, amount: 0.4 }}
                      transition={
                        reduced
                          ? { duration: 0 }
                          : {
                              duration: 0.6,
                              delay: fold.n * 0.1,
                              ease: [0.25, 0.46, 0.45, 0.94],
                            }
                      }
                      style={{
                        transformOrigin: "left",
                        background: `var(${fold.colorVar})`,
                      }}
                      className="h-full"
                    />
                  </div>
                </div>
              ))}
            </div>
          </FadeIn>

          <FadeIn delay={0.15} inView>
            <div className="rounded-3xl border border-primary/30 bg-primary/5 p-6 md:p-8">
              <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
                Fold Selection Score
              </p>
              <p className="mt-4 font-mono text-xl leading-relaxed text-foreground md:text-2xl">
                composite = eval_loss + 0.5 &times; overrefusal_rate
              </p>
              <div className="mt-6 flex flex-col gap-3 text-sm leading-relaxed text-muted-foreground">
                <p>
                  Eval loss alone rewards models that silently over-refuse.
                </p>
                <p>
                  Weighting the overrefusal rate at 0.5 makes it a tiebreaker
                  between folds with similar loss &mdash; not a dominating
                  factor.
                </p>
              </div>
              <p className="mt-6 font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
                Overrefusal measured on the benign_but_scary test suite.
              </p>
            </div>
          </FadeIn>
        </div>
      </div>
    </section>
  );
}
