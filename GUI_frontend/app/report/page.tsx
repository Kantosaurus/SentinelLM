"use client";

import { useRef } from "react";
import { ScrollContainerProvider } from "./_components/scroll-container";
import { ScrollProgress } from "./_components/scroll-progress";
import { PinnedSection } from "./_components/pinned-section";
import { HeroSection } from "./_components/hero-section";
import { ContextSection } from "./_components/context-section";
import { ProblemSection } from "./_components/problem-section";
import { LimitationsSection } from "./_components/limitations-section";
import { ConclusionSection } from "./_components/conclusion-section";
import { ReferencesSection } from "./_components/references-section";

function PlaceholderPinned({ label }: { label: string }) {
  return (
    <div className="flex h-full items-center justify-center">
      <h2 className="font-heading text-3xl text-muted-foreground">{label}</h2>
    </div>
  );
}

function PlaceholderFlat({ label }: { label: string }) {
  return (
    <section className="flex min-h-screen items-center justify-center">
      <h2 className="font-heading text-3xl text-muted-foreground">{label}</h2>
    </section>
  );
}

export default function ReportPage() {
  const scrollRef = useRef<HTMLElement>(null);

  return (
    <ScrollContainerProvider scrollRef={scrollRef}>
      <main
        ref={scrollRef}
        className="relative h-full w-full overflow-y-auto"
      >
        <ScrollProgress />

        <HeroSection />
        <ContextSection />
        <ProblemSection />

        {/* Phase 3 */}
        <PinnedSection heightVh={150} id="datasets">
          {() => <PlaceholderPinned label="Datasets · pending phase 3" />}
        </PinnedSection>
        <PlaceholderFlat label="Training · pending phase 3" />
        <PlaceholderFlat label="K-Fold · pending phase 3" />

        {/* Phase 4-5 */}
        <PlaceholderFlat label="Architecture · pending phase 4" />
        <PlaceholderFlat label="Evaluation · pending phase 5" />
        <PlaceholderFlat label="Comparison · pending phase 5" />

        {/* Phase 6 */}
        <PlaceholderFlat label="Gaps · pending phase 6" />

        <LimitationsSection />
        <ConclusionSection />
        <ReferencesSection />
      </main>
    </ScrollContainerProvider>
  );
}
