"use client";
import { motion } from "motion/react";
import React from "react";

const containerVariants = {
  hidden: {},
  show: {
    transition: {
      staggerChildren: 0.06,
      delayChildren: 0.1,
    },
  },
};

const itemVariants = {
  hidden: { opacity: 0, y: 8, filter: "blur(4px)" },
  show: {
    opacity: 1,
    y: 0,
    filter: "blur(0px)",
    transition: {
      type: "spring" as const,
      stiffness: 300,
      damping: 30,
    },
  },
};

export function StaggerContainer({
  children,
  className,
  delay = 0,
  inView = false,
}: {
  children: React.ReactNode;
  className?: string;
  delay?: number;
  inView?: boolean;
}) {
  const variants = {
    ...containerVariants,
    show: {
      transition: {
        staggerChildren: 0.06,
        delayChildren: 0.1 + delay,
      },
    },
  };

  return (
    <motion.div
      variants={variants}
      initial="hidden"
      {...(inView ? { whileInView: "show" } : { animate: "show" })}
      viewport={inView ? { once: true, amount: 0.2 } : undefined}
      className={className}
    >
      {children}
    </motion.div>
  );
}

export function StaggerItem({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <motion.div variants={itemVariants} className={className}>
      {children}
    </motion.div>
  );
}
