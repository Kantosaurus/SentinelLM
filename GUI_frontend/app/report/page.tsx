import { ScrollArea } from "@/components/ui/scroll-area";

export default function ReportPage() {
  return (
    <ScrollArea className="h-full">
      <article className="prose prose-neutral mx-auto max-w-3xl px-6 py-12 dark:prose-invert">
        <h1>SentineLLM — Project Report</h1>
        <p className="text-muted-foreground">
          Report content will be added here.
        </p>
      </article>
    </ScrollArea>
  );
}
