import { Badge } from "@/components/ui/badge";

export function SuiteSelector({
  suites,
  selected,
  onToggle,
}: {
  suites: string[];
  selected: Set<string>;
  onToggle: (suite: string) => void;
}) {
  return (
    <div>
      <label className="mb-2 block text-sm font-medium text-muted-foreground">
        Benchmark Suites
      </label>
      <div className="flex flex-wrap gap-2">
        {suites.map((suite) => {
          const isSelected = selected.has(suite);
          return (
            <button key={suite} onClick={() => onToggle(suite)}>
              <Badge
                variant="outline"
                className={
                  isSelected
                    ? "border-indigo-200 bg-indigo-50 text-indigo-600 dark:border-indigo-800 dark:bg-indigo-950 dark:text-indigo-400"
                    : "text-muted-foreground"
                }
              >
                {isSelected && "✓ "}
                {suite}
              </Badge>
            </button>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-muted-foreground">
        PromptShield & Neuralchemy datasets always included
      </p>
    </div>
  );
}
