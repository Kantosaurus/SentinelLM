"use client";
import { ScrollArea } from "@/components/ui/scroll-area";
import { FadeIn } from "@/components/ui/fade-in";

export default function ReportPage() {
  return (
    <ScrollArea className="h-full">
      <FadeIn delay={0.1}>
        <article className="prose prose-neutral mx-auto max-w-3xl px-6 py-12 dark:prose-invert">
          <h1>SentineLLM — Project Report</h1>
          <p className="text-muted-foreground">
            Report content will be added here.
          </p>
        </article>
      </FadeIn>
    </ScrollArea>
  );
}
