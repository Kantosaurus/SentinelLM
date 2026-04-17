"use client";

import { motion, type MotionValue } from "motion/react";
import { cn } from "@/lib/utils";

type SectionLabelProps = {
  chapter: string;
  title: string;
  visible: MotionValue<number>;
  className?: string;
};

export function SectionLabel({
  chapter,
  title,
  visible,
  className,
}: SectionLabelProps) {
  return (
    <motion.div
      style={{ opacity: visible }}
      className={cn(
        "fixed left-6 top-6 z-40 rounded-full border border-border bg-background/70 px-3 py-1 font-mono text-xs tracking-wide text-muted-foreground backdrop-blur",
        className,
      )}
    >
      <span>{chapter}</span>
      <span className="mx-2">·</span>
      <span>{title}</span>
    </motion.div>
  );
}
