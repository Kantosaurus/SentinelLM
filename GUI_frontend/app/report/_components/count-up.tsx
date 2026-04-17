"use client";

import * as React from "react";
import {
  animate,
  motion,
  useInView,
  useMotionValue,
  useReducedMotion,
  useTransform,
} from "motion/react";
import { cn } from "@/lib/utils";

type CountUpProps = {
  to: number;
  duration?: number;
  format?: (n: number) => string;
  suffix?: string;
  className?: string;
};

const defaultFormat = (n: number) => Math.round(n).toLocaleString();

export function CountUp({
  to,
  duration = 1.6,
  format = defaultFormat,
  suffix,
  className,
}: CountUpProps) {
  const ref = React.useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.5 });
  const reduced = useReducedMotion();
  const mv = useMotionValue(0);

  // Refs so inline arrow props from callers don't retrigger the animate() effect.
  const formatRef = React.useRef(format);
  formatRef.current = format;
  const suffixRef = React.useRef(suffix);
  suffixRef.current = suffix;

  const display = useTransform(mv, (v) => formatRef.current(v) + (suffixRef.current ?? ""));

  React.useEffect(() => {
    if (!inView) return;
    if (reduced) {
      mv.set(to);
      return;
    }
    const controls = animate(mv, to, { duration, ease: "easeOut" });
    return () => controls.stop();
  }, [inView, reduced, to, duration, mv]);

  return (
    <motion.span ref={ref} className={cn(className)}>
      {display}
    </motion.span>
  );
}
