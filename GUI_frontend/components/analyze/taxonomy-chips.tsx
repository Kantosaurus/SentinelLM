import { Badge } from "@/components/ui/badge";

export function TaxonomyChips({ matches }: { matches: string[] }) {
  if (matches.length === 0) return null;

  return (
    <div className="mb-4 flex flex-wrap gap-1.5">
      {matches.map((id) => (
        <Badge key={id} variant="outline" className="border-indigo-200 bg-indigo-50 text-xs text-indigo-600 dark:border-indigo-800 dark:bg-indigo-950 dark:text-indigo-400">
          {id}
        </Badge>
      ))}
    </div>
  );
}
