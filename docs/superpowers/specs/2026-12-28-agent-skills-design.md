# Agent skills for the cardiac geometry packages

**Goal.** An agent that helps a user with one of these packages knows how to use it, and knows which
of the others to turn to. cardiac-geometries-core already had such a skill; this extends the pattern
to the rest.

| Repository | Skill |
|---|---|
| ComputationalPhysiology/cardiac-geometriesx | `cardiac-geometries` (the hub) |
| ComputationalPhysiology/cardiac-geometries-core | `cardiac-geometries-core-meshing` (existing) |
| finsberg/fenicsx-ldrb | `ldrb-fibers` |
| ComputationalPhysiology/ukb-atlas | `ukb-atlas-meshing` |
| ComputationalPhysiology/fenicsx-warp | `mesh-warping` |
| ComputationalPhysiology/cardiac-coordinates | `ventricular-coordinates` |

## Decisions

- **Each skill lives in the repository it describes**, as a Claude Code plugin
  (`.claude-plugin/marketplace.json`, `plugins/<repository>/`) whose skill folder other agents
  install with `npx skills add`. A shared marketplace repository, or all skills in this one, would
  let the skills drift from the code they describe.
- **Portable text.** The skills name no tool of a particular agent. The slash commands are in the
  READMEs only.
- **Every skill has a "Related skills" section** that lists all the others, when to use each, and how
  to install or read it. It never installs anything by itself.
- **`tests/test_agent_skill.py` keeps the skill honest**: the names, arguments and commands it uses
  must exist, its first example must run, and some of the pitfalls must still be there. The file is
  nearly the same in each repository, except in cardiac-geometries-core, which has its own.
- **The contributing guides ask for the skill to be updated with each new feature**, since no test
  can tell that a feature is missing from it.
- fenicsx-compat and io4dolfinx are left out: users do not call them directly for these tasks.
