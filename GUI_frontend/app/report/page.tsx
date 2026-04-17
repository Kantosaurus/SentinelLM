"use client";

import { useRef } from "react";
import { useMotionValue } from "motion/react";
import { ScrollContainerProvider } from "./_components/scroll-container";
import { ScrollProgress } from "./_components/scroll-progress";
import { PinnedSection } from "./_components/pinned-section";
import { SectionLabel } from "./_components/section-label";

export default function ReportPage() {
  const scrollRef = useRef<HTMLElement>(null);
  const labelVisible = useMotionValue(1);

  return (
    <ScrollContainerProvider scrollRef={scrollRef}>
      <main
        ref={scrollRef}
        className="relative h-full w-full overflow-y-auto"
      >
        <ScrollProgress />
        <SectionLabel chapter="00" title="Intro" visible={labelVisible} />

        <section className="flex h-screen items-center justify-center">
          <h2 className="font-heading text-4xl">Section 1 placeholder</h2>
        </section>

        <PinnedSection heightVh={150} id="pinned-a">
          {() => (
            <div className="flex h-full items-center justify-center">
              <h2 className="font-heading text-4xl">Pinned placeholder A</h2>
            </div>
          )}
        </PinnedSection>

        <section className="flex h-screen items-center justify-center">
          <h2 className="font-heading text-4xl">Section 2 placeholder</h2>
        </section>

        <section className="flex h-screen items-center justify-center">
          <h2 className="font-heading text-4xl">Section 3 placeholder</h2>
        </section>

        <PinnedSection heightVh={150} id="pinned-b">
          {() => (
            <div className="flex h-full items-center justify-center">
              <h2 className="font-heading text-4xl">Pinned placeholder B</h2>
            </div>
          )}
        </PinnedSection>

        <section className="flex h-screen items-center justify-center">
          <h2 className="font-heading text-4xl">Section 4 placeholder</h2>
        </section>
      </main>
    </ScrollContainerProvider>
  );
}
