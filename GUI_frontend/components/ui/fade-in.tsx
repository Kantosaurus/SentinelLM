"use client";
import { motion } from "motion/react";
import React from "react";

export function FadeIn({
  children,
  className,
  delay = 0,
  direction = "up",
  duration = 0.5,
  inView = false,
}: {
  children: React.ReactNode;
  className?: string;
  delay?: number;
  direction?: "up" | "down" | "left" | "right" | "none";
  duration?: number;
  inView?: boolean;
}) {
  const offsets = {
    up: { y: 12 },
    down: { y: -12 },
    left: { x: 12 },
    right: { x: -12 },
    none: {},
  };

  const target = { opacity: 1, filter: "blur(0px)", x: 0, y: 0 };
  const animateProp = inView ? { whileInView: target } : { animate: target };

  return (
    <motion.div
      initial={{ opacity: 0, filter: "blur(4px)", ...offsets[direction] }}
      {...animateProp}
      viewport={inView ? { once: true, amount: 0.3 } : undefined}
      transition={{ duration, delay, ease: [0.25, 0.46, 0.45, 0.94] }}
      className={className}
    >
      {children}
    </motion.div>
  );
}
