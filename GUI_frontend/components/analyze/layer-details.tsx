"use client";
import { useState } from "react";
import { IconChevronDown, IconChevronRight } from "@tabler/icons-react";
import type { LayerResult } from "@/lib/types";
import { LayerRow } from "./layer-row";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

export function LayerDetails({ layers }: { layers: LayerResult[] }) {
  const [open, setOpen] = useState(false);

  if (layers.length === 0) return null;

  return (
    <div className="border-t pt-3 dark:border-neutral-700">
      <button
        onClick={() => setOpen(!open)}
        className="mb-3 flex items-center gap-1.5 text-sm font-medium text-muted-foreground hover:text-foreground"
      >
        {open ? <IconChevronDown className="h-3.5 w-3.5" /> : <IconChevronRight className="h-3.5 w-3.5" />}
        Layer-by-Layer Analysis
      </button>
      {open && (
        <StaggerContainer className="flex flex-col gap-2">
          {layers.map((layer) => (
            <StaggerItem key={layer.layer_name}>
              <LayerRow layer={layer} />
            </StaggerItem>
          ))}
        </StaggerContainer>
      )}
    </div>
  );
}
