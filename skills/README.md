# YELLOW SKILLS LIBRARY (Agent Skills open standard, adopted 2026-11-30)

Each folder = one skill: `SKILL.md` (YAML frontmatter: name, description) + procedure;
optional `scripts/`, `references/`, `assets/`. Progressive disclosure: agents read this
index (or just the frontmatter) first, load the full skill only when relevant.

User mandate 2026-11-30: "give skills — Yellow must evolve." Every successful fix,
experiment, or procedure worth repeating becomes (or updates) a skill here.
The brain daemon's promotions should land as skill updates — the library IS the
organism's growing expertise, portable to any agent (Kimi, server-Kimi, Claude, …).

## Index
| skill | use when |
|---|---|
| `yellow-ops/` | any ops/status/incident task — state, services, laws, phone flows |
| `sandbox-surgery/` | any proposed change to organism code — the immune-system procedure |
| `experiment-fire/` | any engine measurement — pre-reg, variants, FIRE scripts, verdicts |

## Authoring rules
- SKILL.md ≤ ~500 lines; split long material into `references/`.
- Description line = when to load the skill (this is what agents match on).
- Real commands + real paths only; a skill that lies is worse than none.
- Changes to skills = commits on the server repo (skills/ is tracked).
- Mirror: Mac copy at ~/yp_ann/skills/ (server is canonical).
