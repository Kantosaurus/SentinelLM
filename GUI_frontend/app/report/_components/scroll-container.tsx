"use client";

import * as React from "react";

type ScrollContainerRef = React.RefObject<HTMLElement | null>;

const ScrollContainerContext = React.createContext<ScrollContainerRef | null>(
  null,
);

export { ScrollContainerContext };

export function ScrollContainerProvider({
  scrollRef,
  children,
}: {
  scrollRef: ScrollContainerRef;
  children: React.ReactNode;
}) {
  return (
    <ScrollContainerContext.Provider value={scrollRef}>
      {children}
    </ScrollContainerContext.Provider>
  );
}

export function useScrollContainer(): ScrollContainerRef {
  const ctx = React.useContext(ScrollContainerContext);
  if (!ctx) {
    throw new Error(
      "useScrollContainer must be used inside a ScrollContainerProvider",
    );
  }
  return ctx;
}
