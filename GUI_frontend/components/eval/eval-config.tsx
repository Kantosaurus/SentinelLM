import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";

export function EvalConfig({
  sampleSize,
  setSampleSize,
  seed,
  setSeed,
  onStart,
  disabled,
}: {
  sampleSize: number;
  setSampleSize: (n: number) => void;
  seed: number;
  setSeed: (n: number) => void;
  onStart: () => void;
  disabled: boolean;
}) {
  return (
    <div className="space-y-4">
      <div>
        <label className="mb-1.5 block text-sm font-medium text-muted-foreground">
          Sample Size
        </label>
        <Input
          type="number"
          value={sampleSize}
          onChange={(e) => setSampleSize(Number(e.target.value))}
          className="w-32"
          min={1}
        />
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
      <Button
        onClick={onStart}
        disabled={disabled}
        className="bg-gradient-to-br from-indigo-500 to-teal-500 text-white"
      >
        Start Evaluation
      </Button>
    </div>
  );
}
