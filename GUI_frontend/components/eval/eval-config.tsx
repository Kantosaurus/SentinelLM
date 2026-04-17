import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";

export function EvalConfig({
  sampleSize,
  setSampleSize,
  combinedSampleSize,
  setCombinedSampleSize,
  shuffleCases,
  setShuffleCases,
  perturbPrompts,
  setPerturbPrompts,
  perturbProb,
  setPerturbProb,
  seed,
  setSeed,
  useFullDataset,
  setUseFullDataset,
  modelVariant,
  setModelVariant,
  tunedAvailable,
  onStart,
  onStartSuites,
  disableStart,
  disableStartSuites,
}: {
  sampleSize: number;
  setSampleSize: (n: number) => void;
  combinedSampleSize: number | null;
  setCombinedSampleSize: (n: number | null) => void;
  shuffleCases: boolean;
  setShuffleCases: (b: boolean) => void;
  perturbPrompts: boolean;
  setPerturbPrompts: (b: boolean) => void;
  perturbProb: number;
  setPerturbProb: (n: number) => void;
  seed: number;
  setSeed: (n: number) => void;
  useFullDataset: boolean;
  setUseFullDataset: (v: boolean) => void;
  modelVariant: "tuned" | "base";
  setModelVariant: (v: "tuned" | "base") => void;
  tunedAvailable: boolean;
  onStart: () => void;
  onStartSuites: () => void;
  disableStart: boolean;
  disableStartSuites: boolean;
}) {
  return (
    <div className="space-y-4">
      <div>
        <label className="mb-1.5 block text-sm font-medium text-muted-foreground">
          Model
        </label>
        <div
          role="group"
          aria-label="Model variant"
          className="inline-flex overflow-hidden rounded-md border border-input"
        >
          <button
            type="button"
            onClick={() => setModelVariant("tuned")}
            disabled={!tunedAvailable}
            aria-pressed={modelVariant === "tuned"}
            className={`px-3 py-1.5 text-sm transition-colors disabled:opacity-50 disabled:cursor-not-allowed ${
              modelVariant === "tuned"
                ? "bg-primary text-primary-foreground"
                : "bg-transparent hover:bg-muted"
            }`}
          >
            Fine-tuned
          </button>
          <button
            type="button"
            onClick={() => setModelVariant("base")}
            aria-pressed={modelVariant === "base"}
            className={`border-l border-input px-3 py-1.5 text-sm transition-colors ${
              modelVariant === "base"
                ? "bg-primary text-primary-foreground"
                : "bg-transparent hover:bg-muted"
            }`}
          >
            Base Qwen
          </button>
        </div>
        {!tunedAvailable && (
          <p className="mt-1 text-xs text-muted-foreground">
            Fine-tuned adapter not loaded on the server; only base is available.
          </p>
        )}
      </div>
      <div>
        <label className="mb-1.5 block text-sm font-medium text-muted-foreground">
          Sample Size (per dataset)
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
          Combined Sample Size (optional)
        </label>
        <div className="flex items-center gap-2">
          <Input
            type="number"
            value={combinedSampleSize ?? ""}
            onChange={(e) => {
              const v = e.target.value.trim();
              setCombinedSampleSize(v === "" ? null : Number(v));
            }}
            className="w-32"
            min={1}
            placeholder="(disabled)"
          />
          <span className="text-xs text-muted-foreground">
            If set, combines PromptShield+Neuralchemy then samples total.
          </span>
        </div>
      </div>
      <div className="space-y-2">
        <label className="flex items-center gap-2 text-sm text-muted-foreground">
          <input
            type="checkbox"
            checked={shuffleCases}
            onChange={(e) => setShuffleCases(e.target.checked)}
          />
          Shuffle cases
        </label>
        <label className="flex items-center gap-2 text-sm text-muted-foreground">
          <input
            type="checkbox"
            checked={perturbPrompts}
            onChange={(e) => setPerturbPrompts(e.target.checked)}
          />
          Perturb prompts (small random edits)
        </label>
        {perturbPrompts && (
          <div className="flex items-center gap-2">
            <label className="text-sm text-muted-foreground">Perturb prob</label>
            <Input
              type="number"
              value={perturbProb}
              onChange={(e) => setPerturbProb(Number(e.target.value))}
              className="w-32"
              min={0}
              max={1}
              step={0.05}
            />
          </div>
        )}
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
