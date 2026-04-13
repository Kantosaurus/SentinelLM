"use client";
import type { DemoScenario } from "@/lib/types";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

export function DemoScenarios({
  scenarios,
  onSelect,
}: {
  scenarios: DemoScenario[];
  onSelect: (content: string) => void;
}) {
  return (
    <StaggerContainer className="flex flex-col items-center justify-center h-full gap-10 px-6">
      <StaggerItem className="text-center max-w-md">
        <h1 className="font-heading text-3xl font-bold tracking-tight text-foreground">
          SentineLLM
        </h1>
        <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
          Paste a prompt to analyze for injection attacks, jailbreaks, and other security threats.
        </p>
      </StaggerItem>
      <StaggerItem className="flex flex-wrap justify-center gap-2.5 max-w-lg">
        {scenarios.map((scenario) => (
          <button
            key={scenario.label}
            onClick={() => onSelect(scenario.content)}
            className="rounded-lg border border-border bg-card px-4 py-2.5 text-[13px] font-medium text-foreground/80 transition-all hover:border-primary/30 hover:bg-primary/5 hover:text-foreground dark:hover:bg-primary/10"
          >
            {scenario.label}
          </button>
        ))}
      </StaggerItem>
    </StaggerContainer>
  );
}
