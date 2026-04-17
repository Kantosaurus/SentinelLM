"use client";

import * as React from "react";
import { useScroll, type MotionValue } from "motion/react";
import { cn } from "@/lib/utils";
import { useScrollContainer } from "./scroll-container";

type PinnedSectionProps = {
  heightVh: number;
  id?: string;
  className?: string;
  children: (progress: MotionValue<number>) => React.ReactNode;
};

export function PinnedSection({
  heightVh,
  id,
  className,
  children,
}: PinnedSectionProps) {
  const outerRef = React.useRef<HTMLDivElement>(null);
  const container = useScrollContainer();

  const { scrollYProgress } = useScroll({
    target: outerRef,
    container,
    offset: ["start start", "end end"],
  });

  return (
    <div
      ref={outerRef}
      id={id}
      style={{ height: `${heightVh}vh` }}
      className={cn("relative w-full", className)}
    >
      <div className="sticky top-0 h-screen w-full overflow-hidden">
        {children(scrollYProgress)}
      </div>
    </div>
  );
}
