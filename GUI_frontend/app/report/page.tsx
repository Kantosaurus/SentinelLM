"use client";

import { useRef } from "react";
import { ScrollContainerProvider } from "./_components/scroll-container";
import { ScrollProgress } from "./_components/scroll-progress";
import { HeroSection } from "./_components/hero-section";
import { ContextSection } from "./_components/context-section";
import { ProblemSection } from "./_components/problem-section";
import { DatasetsSection } from "./_components/datasets-section";
import { TrainingSection } from "./_components/training-section";
import { KFoldSection } from "./_components/kfold-section";
import { ArchitectureSection } from "./_components/architecture-section";
import { EvaluationSection } from "./_components/evaluation-section";
import { ComparisonSection } from "./_components/comparison-section";
import { GapsSection } from "./_components/gaps-section";
import { LimitationsSection } from "./_components/limitations-section";
import { ConclusionSection } from "./_components/conclusion-section";
import { ReferencesSection } from "./_components/references-section";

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
        <DatasetsSection />
        <TrainingSection />
        <KFoldSection />
        <ArchitectureSection />
        <EvaluationSection />
        <ComparisonSection />
        <GapsSection />
        <LimitationsSection />
        <ConclusionSection />
        <ReferencesSection />
      </main>
    </ScrollContainerProvider>
  );
}
