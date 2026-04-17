"use client";

import * as React from "react";
import {
  animate,
  useInView,
  useMotionValue,
  useMotionValueEvent,
  useReducedMotion,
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
  const [display, setDisplay] = React.useState<string>(() => format(0));

  useMotionValueEvent(mv, "change", (v) => {
    setDisplay(format(v));
  });

  React.useEffect(() => {
    if (!inView) return;
    if (reduced) {
      mv.set(to);
      setDisplay(format(to));
      return;
    }
    const controls = animate(mv, to, { duration, ease: "easeOut" });
    return () => controls.stop();
  }, [inView, reduced, to, duration, mv, format]);

  return (
    <span ref={ref} className={cn(className)}>
      {display}
      {suffix}
    </span>
  );
}
