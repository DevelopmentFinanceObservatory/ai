"""Surface probes used by the rollback transport."""

DATASETS_PREFIX = "/api/datasets"
GRAPH_PREFIX = "/api/graph"
SKILLS_PREFIX = "/api/skills"

LEGACY_SURFACE_PROBES = {
    DATASETS_PREFIX: f"{DATASETS_PREFIX}/capabilities",
    GRAPH_PREFIX: f"{GRAPH_PREFIX}/capabilities",
}
LEGACY_SKILLS_PROBE = f"{SKILLS_PREFIX}/healthz"
