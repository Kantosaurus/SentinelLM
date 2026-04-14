import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";

export function EvalConfig({
  sampleSize,
  setSampleSize,
  seed,
  setSeed,
  useFullDataset,
  setUseFullDataset,
  onStart,
  onStartSuites,
  disableStart,
  disableStartSuites,
}: {
  sampleSize: number;
  setSampleSize: (n: number) => void;
  seed: number;
  setSeed: (n: number) => void;
  useFullDataset: boolean;
  setUseFullDataset: (v: boolean) => void;
  onStart: () => void;
  onStartSuites: () => void;
  disableStart: boolean;
  disableStartSuites: boolean;
}) {
  return (
    <div className="space-y-4">
      <div>
        <label className="mb-1.5 block text-sm font-medium text-muted-foreground">
          Sample Size <span className="font-normal text-muted-foreground/60">(total across both datasets)</span>
        </label>
        <Input
          type="number"
          value={sampleSize}
          onChange={(e) => setSampleSize(Number(e.target.value))}
          className="w-32"
          min={2}
          disabled={useFullDataset}
        />
      </div>
      <div className="flex items-center gap-2">
        <input
          type="checkbox"
          id="use-full-dataset"
          checked={useFullDataset}
          onChange={(e) => setUseFullDataset(e.target.checked)}
          className="h-4 w-4 rounded border-input accent-primary"
        />
        <label htmlFor="use-full-dataset" className="text-sm text-muted-foreground">
          Use full dataset
        </label>
      </div>
      <div>
        <label className="mb-1.5 block text-sm font-medium text-muted-foreground">
          Random Seed
        </label>
        <Input
          type="number"
          value={seed}
          onChange={(e) => setSeed(Number(e.target.value))}
          className="w-32"
        />
      </div>
      <div className="flex gap-2">
        <Button
          onClick={onStart}
          disabled={disableStart}
        >
          Start Evaluation
        </Button>
        <Button
          onClick={onStartSuites}
          disabled={disableStartSuites}
          
        >
          Start Benchmark Suites
        </Button>
      </div>
    </div>
  );
}
