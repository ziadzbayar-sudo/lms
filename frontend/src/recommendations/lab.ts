/** Pure helpers of the algorithm lab (no React), unit-tested in `lab.test.ts`. */

import type { AlgorithmInfo, HistoryRelation, ModelState, ParameterValue } from "@/api/types";

export type Parameters = Record<string, ParameterValue>;

/** Every parameter at its declared default. */
export function defaultParameters(algorithm: AlgorithmInfo): Parameters {
  return Object.fromEntries(
    Object.entries(algorithm.parameters).map(([name, spec]) => [name, spec.default]),
  );
}

/** Defaults, overridden by the saved values that this algorithm still declares. */
export function withSaved(algorithm: AlgorithmInfo, saved: Parameters): Parameters {
  const result = defaultParameters(algorithm);
  for (const [name, value] of Object.entries(saved)) {
    if (name in result) result[name] = value;
  }
  return result;
}

/** Only the values that differ from the defaults (what is worth showing). */
export function changedParameters(algorithm: AlgorithmInfo, values: Parameters): Parameters {
  return Object.fromEntries(
    Object.entries(values).filter(([name, value]) => algorithm.parameters[name]?.default !== value),
  );
}

/** "python, données ,, Réseaux" -> ["python", "données", "Réseaux"] (no duplicates). */
export function parseInterests(text: string): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const raw of text.split(",")) {
    const value = raw.trim().replace(/\s+/g, " ");
    const key = value.toLocaleLowerCase("fr");
    if (value && !seen.has(key)) {
      seen.add(key);
      result.push(value);
    }
  }
  return result;
}

export const RELATION_LABELS: Record<HistoryRelation, string> = {
  enrolled: "Suivi",
  completed: "Terminé",
  favorite: "Favori",
};

export const MODEL_STATE_LABELS: Record<ModelState, string> = {
  not_installed: "Non installé",
  not_prepared: "Installé, non préparé",
  loading: "Préparation en cours…",
  ready: "Prêt",
  error: "Erreur",
};

/** Labels of the numbers an algorithm attaches to each recommendation. */
export const DETAIL_LABELS: Record<string, string> = {
  // Cosines for TF-IDF, LSA and embeddings; raw BM25 points for BM25.
  interest_similarity: "Part de l’intérêt le plus proche",
  history_similarity: "Part du cours suivi le plus proche",
  mmr: "Score MMR au moment du choix",
  lexical: "Score lexical (TF-IDF)",
  semantic: "Score sémantique (embeddings)",
  recent_enrolments: "Inscriptions récentes",
  answers: "Nombre d’avis",
  similarity: "Similarité au cours suivi le plus proche",
  neighbours: "Voisins l’ayant suivi",
  contribution: "Contribution du cours suivi le plus proche",
  confidence: "Confiance de la règle",
  lift: "Lift de la règle",
  support_count: "Apprenants ayant suivi les deux",
  content: "Part du contenu",
  collaborative: "Part du collaboratif",
  rules: "Part des règles",
  popular: "Part de la popularité",
  stage_one: "Score de l’étape 1 (normalisé)",
};

/**
 * What an algorithm reports about its run, as French sentences
 * (branch taken, components skipped, level used…).
 */
export function describeMetadata(metadata: Record<string, unknown>): string[] {
  const lines: string[] = [];
  const text = (key: string) => (typeof metadata[key] === "string" ? metadata[key] : null);
  const number = (key: string) => (typeof metadata[key] === "number" ? metadata[key] : null);
  const branch = text("branch");
  if (branch)
    lines.push(`Branche choisie : ${branch}${text("why") ? ` (${text("why") ?? ""})` : ""}.`);
  const level = text("learner_level");
  if (level) {
    const source = {
      declared: "déclaré",
      inferred: "déduit des cours terminés",
      default: "par défaut",
    }[text("level_source") ?? "default"];
    lines.push(`Niveau de l’apprenant : ${level} (${source ?? "par défaut"}).`);
  }
  const removed = number("removed_by_rules");
  if (removed !== null) {
    lines.push(
      `Les règles ont écarté ${String(removed)} cours sur ${String(number("proposed") ?? 0)} proposés.`,
    );
  }
  if (number("components") !== null)
    lines.push(`${String(number("components"))} dimensions latentes.`);
  if (number("factors") !== null) lines.push(`${String(number("factors"))} facteurs latents.`);
  if (number("neighbours_used") !== null)
    lines.push(`${String(number("neighbours_used"))} voisins consultés.`);
  if (text("model")) lines.push(`Modèle : ${text("model") ?? ""}.`);
  const skipped = metadata.skipped;
  if (skipped && typeof skipped === "object") {
    for (const [label, why] of Object.entries(skipped as Record<string, string>)) {
      lines.push(`Composante ignorée — ${label} : ${why}`);
    }
  }
  return lines;
}

/** 0.123456 -> "0,123"; integers stay integers. */
export function formatScore(value: number): string {
  if (Number.isInteger(value)) return String(value);
  return value.toLocaleString("fr-FR", { maximumFractionDigits: 3, minimumFractionDigits: 3 });
}
