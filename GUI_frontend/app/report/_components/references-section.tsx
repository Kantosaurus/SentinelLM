"use client";

import { IconChevronDown } from "@tabler/icons-react";
import { FadeIn } from "@/components/ui/fade-in";

type Reference = {
  citation: string;
  title: string;
  trailing: string;
  href?: string;
};

// Ordered per the report's bibliography. Titles render italic; URLs become primary-underlined links.
const references: Reference[] = [
  {
    citation: "Geng, T., Xu, Z., Qu, Y., & Wong, E. W. (2026).",
    title: "Prompt injection attacks on large language models: A survey.",
    trailing: "",
    href: "https://www.techscience.com/cmc/v87n1/66084/html",
  },
  {
    citation: "Gulyamov, S., et al. (2026).",
    title:
      "Prompt injection attacks in large language models and AI Agent Systems.",
    trailing: "",
    href: "https://doi.org/10.3390/info17010054",
  },
  {
    citation: "Luo, J., et al. (2025).",
    title:
      "Large language model agent: A survey on methodology, applications and challenges.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2503.21460",
  },
  {
    citation: "Tang, Y., Liu, Y., Lan, J., Yan, Z., & Gelenbe, E. (2025).",
    title:
      "Security of LLM-based agents regarding attacks, defenses, and applications.",
    trailing: "",
    href: "https://doi.org/10.1016/j.inffus.2025.103941",
  },
  {
    citation:
      "Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., & Fredrikson, M. (2023).",
    title:
      "Universal and transferable adversarial attacks on aligned language models.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2307.15043",
  },
  {
    citation: "Emergent Mind. (2025).",
    title: "LlamaGuard: LLM safety guardrails.",
    trailing: "",
    href: "https://www.emergentmind.com/topics/llamaguard",
  },
  {
    citation: "Hu, Z., Piet, J., Zhao, G., Jiao, J., & Wagner, D. (2024).",
    title: "Toxicity detection for free.",
    trailing: "NeurIPS 2024.",
  },
  {
    citation:
      "Chen, Y.-S., Huang, S.-Y., Yang, C.-L., & Chen, Y.-N. (2026).",
    title:
      "TraceSafe: A systematic assessment of LLM guardrails on multi-step tool-calling trajectories.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2604.07223",
  },
  {
    citation: "Padhi, I., et al. (2025).",
    title: "Granite Guardian: Comprehensive LLM safeguarding.",
    trailing: "NAACL 2025 Industry Track.",
  },
  {
    citation: "Young, R. J. (2025).",
    title:
      "Evaluating the robustness of large language model safety guardrails against adversarial attacks.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2511.22047",
  },
  {
    citation: "Mehrotra, A., et al. (2023).",
    title: "Tree of attacks: Jailbreaking black-box LLMs automatically.",
    trailing: "NeurIPS 2024.",
    href: "https://doi.org/10.48550/arXiv.2312.02119",
  },
  {
    citation: "Wen, X., et al. (2026).",
    title:
      "MAGIC: A co-evolving attacker–defender adversarial game for robust LLM safety.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2602.01539",
  },
  {
    citation:
      "Ferrag, M. A., Tihanyi, N., Hamouda, D., Maglaras, L., & Debbah, M. (2025).",
    title:
      "From prompt injections to protocol exploits: Threats in LLM-powered AI agents workflows.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2506.23260",
  },
  {
    citation: "Mazeika, M., et al. (2024).",
    title:
      "HarmBench: A standardized evaluation framework for automated red teaming and robust refusal.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2402.04249",
  },
  {
    citation: "Ono, S., et al. (2026).",
    title: "Mitigating reward hacking in RLHF via advantage sign robustness.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2604.02986",
  },
  {
    citation:
      "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023).",
    title:
      "Direct preference optimization: Your language model is secretly a reward model.",
    trailing: "NeurIPS 2023.",
    href: "https://doi.org/10.48550/arXiv.2305.18290",
  },
  {
    citation: "Padhi, I., et al. (2024).",
    title: "Granite Guardian.",
    trailing: "",
    href: "https://doi.org/10.48550/arXiv.2412.07724",
  },
];

export function ReferencesSection() {
  return (
    <section className="relative w-full">
      <div className="mx-auto w-full max-w-6xl px-6 md:px-8 py-24 md:py-32">
        <FadeIn>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
            12 &middot; References
          </p>
        </FadeIn>

        <FadeIn delay={0.1}>
          <details className="group mt-8 rounded-2xl border border-border bg-card/50 [&_summary::-webkit-details-marker]:hidden">
            <summary className="flex cursor-pointer list-none items-center justify-between gap-4 px-6 py-5 font-heading text-lg font-semibold tracking-tight text-foreground">
              <span>Full bibliography (17 sources)</span>
              <IconChevronDown
                className="h-5 w-5 shrink-0 text-muted-foreground transition-transform duration-300 group-open:rotate-180"
                aria-hidden
              />
            </summary>
            <ol className="list-decimal list-inside border-t border-border px-6 py-4">
              {references.map((ref) => (
                <li
                  key={ref.title}
                  className="py-2 text-sm leading-relaxed text-muted-foreground"
                >
                  <span className="text-foreground/80">{ref.citation}</span>{" "}
                  <em>{ref.title}</em>
                  {ref.trailing ? <> {ref.trailing}</> : null}
                  {ref.href ? (
                    <>
                      {" "}
                      <a
                        href={ref.href}
                        target="_blank"
                        rel="noreferrer"
                        className="break-all text-primary underline-offset-4 hover:underline"
                      >
                        {ref.href}
                      </a>
                    </>
                  ) : null}
                </li>
              ))}
            </ol>
          </details>
        </FadeIn>
      </div>
    </section>
  );
}
