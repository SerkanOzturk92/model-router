"""DOMAIN A: software engineering."""

from __future__ import annotations

from ..core.agents import AgentRole, obj
from ..core.approval import Checkpoint, Risk
from ..core.domain import Domain, TaskCategory
from ..core.policies import SHARED_POLICIES
from ..core.workflow import Step, WorkflowTemplate

D = "software"

CAPABILITIES: dict[str, str] = {
    "code_generation": "Writes new code",
    "code_reasoning": "Reads and reasons about existing code",
    "debugging": "Finds root causes from symptoms, logs and traces",
    "refactoring": "Restructures code without changing behaviour",
    "architecture_design": "System and module design, trade-offs",
    "test_generation": "Writes and runs tests",
    "security_analysis": "Finds vulnerabilities and unsafe patterns",
    "ui_design": "Frontend layout, accessibility and styling",
    "devops": "CI/CD, containers, infrastructure",
    "game_engine_knowledge": "Godot / Unity / Unreal and game-loop specifics",
}


def cat(name, description, tasks, caps, keywords, workflow=None, agent=None) -> TaskCategory:
    return TaskCategory(name, D, description, tuple(tasks), tuple(caps), tuple(keywords),
                        workflow, agent)


CATEGORIES = {c.name: c for c in [
    cat("frontend", "UI and client code", ["components", "styling", "accessibility"],
        ["code_generation", "ui_design"],
        ["frontend", "react", "vue", "svelte", "css", "tailwind", "html", "component",
         "ui", "arayüz", "responsive"], "feature", "implementer"),
    cat("backend", "Services, APIs and data", ["APIs", "databases", "jobs"],
        ["code_generation", "code_reasoning"],
        ["backend", "api", "endpoint", "database", "veritabanı", "sql", "server", "rest",
         "graphql", "queue"], "feature", "implementer"),
    cat("architecture", "Design and structure", ["system design", "module boundaries"],
        ["architecture_design", "long_context", "reasoning"],
        ["architecture", "mimari", "system design", "scalability", "microservice",
         "module boundar", "design doc", "adr"], None, "architect"),
    cat("debugging", "Finding and fixing bugs", ["crashes", "wrong output", "regressions"],
        ["debugging", "code_reasoning"],
        ["bug", "error", "hata", "crash", "çöküyor", "debug", "stack trace", "exception",
         "traceback", "fails", "broken", "çalışmıyor"], "bugfix", "debugger"),
    cat("refactoring", "Restructuring code", ["cleanup", "renames", "deepening modules"],
        ["refactoring", "code_reasoning"],
        ["refactor", "clean up", "temizle", "rename", "simplify", "technical debt",
         "dead code"], None, "implementer"),
    cat("testing", "Tests and coverage", ["unit", "integration", "e2e"],
        ["test_generation", "code_reasoning"],
        ["unit test", "integration test", "coverage", "pytest", "jest", "tdd", "test yaz",
         "tests"], None, "test_engineer"),
    cat("security", "Security review", ["vulnerabilities", "auth", "secrets"],
        ["security_analysis", "code_reasoning"],
        ["security", "güvenlik", "vulnerability", "xss", "sql injection", "csrf", "auth",
         "secret", "cve"], None, "security_auditor"),
    cat("devops", "Build, deploy and infrastructure", ["CI", "containers", "deploys"],
        ["devops", "tool_use"],
        ["ci", "docker", "kubernetes", "deploy", "pipeline", "github actions", "terraform",
         "build server"], None, "devops_engineer"),
    cat("game_development", "Game code and engines", ["mechanics", "scenes", "shaders"],
        ["game_engine_knowledge", "code_generation"],
        ["godot", "gdscript", "unity", "unreal", "game dev", "oyun geliştir",
         "game mechanic", "shader", "tilemap", "sprite", "itch.io"], "feature", "game_developer"),
]}

_code_in = obj({"request": "string"}, {"files": "string[]", "context": "string"})
_code_out = obj({"summary": "string"}, {"diff": "string", "tests": "string[]"})

AGENTS = {a.name: a for a in [
    AgentRole("architect", D, "Designs systems and module boundaries.",
              ("design", "trade-off analysis", "ADRs"),
              ("architecture_design", "code_reasoning", "long_context", "reasoning",
               "structured_output"), _code_in, _code_out, "quality_first", ("reasoning_llm",)),
    AgentRole("implementer", D, "Writes and refactors code.",
              ("features", "refactors", "frontend and backend changes"),
              ("code_generation", "code_reasoning", "refactoring", "ui_design", "tool_use"),
              _code_in, _code_out, "balanced", ("reasoning_llm",)),
    AgentRole("debugger", D, "Reproduces and fixes bugs.",
              ("reproduction", "root cause", "fix"),
              ("debugging", "code_reasoning", "code_generation", "tool_use"),
              _code_in, _code_out, "quality_first", ("reasoning_llm",)),
    AgentRole("test_engineer", D, "Writes and runs tests.",
              ("unit and integration tests", "regression tests"),
              ("test_generation", "code_reasoning", "code_generation", "tool_use"),
              _code_in, _code_out, "balanced", ("reasoning_llm",)),
    AgentRole("security_auditor", D, "Reviews code for vulnerabilities.",
              ("threat review", "findings with severity"),
              ("security_analysis", "code_reasoning", "reasoning"),
              _code_in, obj({"findings": "object[]"}), "quality_first", ("reasoning_llm",)),
    AgentRole("devops_engineer", D, "CI/CD and infrastructure.",
              ("pipelines", "containers", "deploys"),
              ("devops", "tool_use", "code_generation"), _code_in, _code_out, "balanced",
              ("reasoning_llm",)),
    AgentRole("game_developer", D, "Engine-specific game code.",
              ("mechanics", "scenes", "shaders", "builds"),
              ("game_engine_knowledge", "code_generation", "code_reasoning", "debugging",
               "tool_use"), _code_in, _code_out, "balanced", ("reasoning_llm",)),
    AgentRole("code_reviewer", D, "Reviews diffs before they land.",
              ("correctness review", "standards review"),
              ("code_reasoning", "security_analysis", "reasoning"),
              obj({"diff": "string"}), obj({"findings": "object[]"}), "quality_first",
              ("reasoning_llm",)),
]}

WORKFLOWS = {w.name: w for w in [
    WorkflowTemplate("bugfix", D, "Reproduce, fix, test, review.", (
        Step("reproduce", "Reproduce the bug", "debugger", ("debugging", "tool_use")),
        Step("root_cause", "Find the root cause", "debugger", ("debugging", "code_reasoning"),
             depends_on=("reproduce",)),
        Step("fix", "Implement the fix", "debugger", ("code_generation",), artifact="text",
             depends_on=("root_cause",)),
        Step("regression_test", "Add a regression test", "test_engineer", ("test_generation",),
             artifact="text", depends_on=("fix",)),
        Step("review", "Review the change", "code_reviewer", ("code_reasoning",),
             depends_on=("fix", "regression_test"), checkpoint=Checkpoint.CODE_CHANGE.value),
    ), "quality_first"),
    WorkflowTemplate("feature", D, "Design, implement, test, review.", (
        Step("design", "Sketch the design", "architect", ("architecture_design",), artifact="plan",
             checkpoint=Checkpoint.CODE_CHANGE.value),
        Step("implement", "Implement", "implementer", ("code_generation",), artifact="text",
             depends_on=("design",)),
        Step("tests", "Write tests", "test_engineer", ("test_generation",), artifact="text",
             depends_on=("implement",)),
        Step("security", "Security pass", "security_auditor", ("security_analysis",),
             depends_on=("implement",), risk=Risk.LOW),
        Step("review", "Review", "code_reviewer", ("code_reasoning",),
             depends_on=("tests", "security"), checkpoint=Checkpoint.CODE_CHANGE.value),
    ), "balanced"),
]}

DOMAIN = Domain("software", "Software engineering", CAPABILITIES, CATEGORIES, AGENTS,
                WORKFLOWS, tuple(SHARED_POLICIES))
