import { IconDownload } from "@tabler/icons-react";
import { getEvalDownloadUrl } from "@/lib/api";
import { buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function DownloadButton({ runId }: { runId: string | null }) {
  if (!runId) return null;

  return (
    <a
      href={getEvalDownloadUrl(runId)}
      download
      className={cn(buttonVariants({ variant: "outline" }), "mt-4 w-full")}
    >
      <IconDownload className="mr-2 h-4 w-4" />
      Download CSV
    </a>
  );
}
