"use client";

import { motion, useScroll, type MotionValue } from "motion/react";
import { cn } from "@/lib/utils";
import { useScrollContainer } from "./scroll-container";

export function useScrollYProgress(): MotionValue<number> {
  const container = useScrollContainer();
  const { scrollYProgress } = useScroll({ container });
  return scrollYProgress;
}

export function ScrollProgress({ className }: { className?: string }) {
  const scrollYProgress = useScrollYProgress();

  return (
    <motion.div
      aria-hidden
      style={{ scaleY: scrollYProgress, transformOrigin: "top" }}
      className={cn(
        "pointer-events-none fixed right-2 top-0 z-50 h-screen w-[2px] bg-primary/70",
        className,
      )}
    />
  );
}
