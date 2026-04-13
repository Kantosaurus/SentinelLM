"use client";
import { useTheme } from "next-themes";
import { IconSun, IconMoon } from "@tabler/icons-react";
import { useSidebar } from "@/components/ui/sidebar";
import { motion } from "motion/react";

export function ThemeToggle() {
  const { theme, setTheme } = useTheme();
  const { open, animate } = useSidebar();

  return (
    <button
      onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
      className="group/sidebar flex items-center justify-start gap-2 rounded-md px-2 py-2"
    >
      {theme === "dark" ? (
        <IconMoon className="h-5 w-5 shrink-0 text-neutral-700 dark:text-neutral-200" />
      ) : (
        <IconSun className="h-5 w-5 shrink-0 text-neutral-700 dark:text-neutral-200" />
      )}
      <motion.span
        animate={{
          display: animate ? (open ? "inline-block" : "none") : "inline-block",
          opacity: animate ? (open ? 1 : 0) : 1,
        }}
        className="!m-0 inline-block !p-0 text-sm text-neutral-700 transition duration-150 group-hover/sidebar:translate-x-1 whitespace-pre dark:text-neutral-200"
      >
        {theme === "dark" ? "Dark mode" : "Light mode"}
      </motion.span>
    </button>
  );
}
