import type { AnalysisResult } from "@/lib/types";
import { VerdictHeader } from "./verdict-header";
import { FlaggedText } from "./flagged-text";
import { TaxonomyChips } from "./taxonomy-chips";
import { LayerDetails } from "./layer-details";

export function AnalysisMessage({ result, userContent }: { result: AnalysisResult; userContent: string }) {
  return (
    <div className="flex justify-start">
      <div className="max-w-[680px] rounded-xl rounded-tl-sm border border-border bg-card p-5 shadow-sm dark:shadow-none">
        <VerdictHeader summary={result.summary} />
        <FlaggedText content={userContent} layers={result.layers} />
        <TaxonomyChips matches={result.taxonomy_matches} />
        <LayerDetails layers={result.layers} />
      </div>
    </div>
  );
}
