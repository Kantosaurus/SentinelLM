"use client";

import * as React from "react";
import { motion, useTransform, type MotionValue } from "motion/react";

type MotionPathProps = React.ComponentProps<typeof motion.path>;

type RevealPathProps = Omit<MotionPathProps, "style" | "ref"> & {
  d: string;
  progress: MotionValue<number>;
  range?: [number, number];
};

export function RevealPath({
  d,
  progress,
  range = [0, 1],
  ...rest
}: RevealPathProps) {
  const pathLength = useTransform(progress, range, [0, 1]);
  return <motion.path d={d} style={{ pathLength }} {...rest} />;
}
