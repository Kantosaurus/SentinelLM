import { Progress } from "@/components/ui/progress";

export function EvalProgressBar({
  done,
  total,
}: {
  done: number;
  total: number;
}) {
  const percent = total > 0 ? (done / total) * 100 : 0;

  return (
    <div className="rounded-xl border bg-neutral-50 p-4 dark:border-neutral-700 dark:bg-neutral-800/50">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-sm font-medium text-foreground">Progress</span>
        <span className="text-sm text-muted-foreground">
          {done} / {total}
        </span>
      </div>
      <Progress value={percent} className="h-1.5" />
    </div>
  );
}
