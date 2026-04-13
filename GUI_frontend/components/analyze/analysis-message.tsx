import type { AnalysisResult } from "@/lib/types";
import { VerdictHeader } from "./verdict-header";
import { FlaggedText } from "./flagged-text";
import { TaxonomyChips } from "./taxonomy-chips";
import { LayerDetails } from "./layer-details";

export function AnalysisMessage({ result, userContent }: { result: AnalysisResult; userContent: string }) {
  return (
    <div className="flex justify-start">
      <div className="max-w-[650px] rounded-2xl rounded-tl-sm border bg-neutral-50 p-5 dark:border-neutral-700 dark:bg-neutral-800/50">
        <VerdictHeader summary={result.summary} />
        <FlaggedText content={userContent} layers={result.layers} />
        <TaxonomyChips matches={result.taxonomy_matches} />
        <LayerDetails layers={result.layers} />
      </div>
    </div>
  );
}
