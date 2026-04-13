import type { DemoScenario } from "@/lib/types";

export function DemoScenarios({
  scenarios,
  onSelect,
}: {
  scenarios: DemoScenario[];
  onSelect: (content: string) => void;
}) {
  return (
    <div className="flex flex-col items-center justify-center h-full gap-8">
      <div className="text-center">
        <h2 className="text-2xl font-bold text-foreground">SentineLLM</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          Paste a prompt to analyze it for security threats
        </p>
      </div>
      <div className="flex flex-wrap justify-center gap-2 max-w-lg">
        {scenarios.map((scenario) => (
          <button
            key={scenario.label}
            onClick={() => onSelect(scenario.content)}
            className="rounded-xl border bg-white px-4 py-2 text-sm text-neutral-600 transition-colors hover:bg-neutral-50 dark:border-neutral-700 dark:bg-neutral-800 dark:text-neutral-300 dark:hover:bg-neutral-700"
          >
            {scenario.label}
          </button>
        ))}
      </div>
    </div>
  );
}
