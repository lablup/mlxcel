# Print the `make help` target listing from the `target: ## description`
# comments in the Makefile.
#
# Every documented target is printed exactly once: a target joins the first
# group in GROUPS whose pattern matches its name, and anything no pattern claims
# lands in "Other Targets" so a new target can never silently disappear from the
# help. Patterns match the target name only, never the description, because
# matching descriptions is what used to list `docs-serve` four times.
#
# Usage: awk -v cyan=... -v bold=... -v reset=... -f scripts/make_help.awk Makefile

BEGIN {
    n = 0
    group[++n] = "Build Targets";        pat[n] = "^(build|build-.*|release|release-.*|debug|recipes-registry)$"
    group[++n] = "IREE Backend Targets"; pat[n] = "^iree(-.*)?$"
    group[++n] = "WebUI Targets";        pat[n] = "^(webui|serve-webui.*|verify-webui.*)$"
    group[++n] = "Run Targets";          pat[n] = "^(run|run-.*|serve|serve-.*|models|example-.*)$"
    group[++n] = "Test & Lint Targets";  pat[n] = "^(test|test-.*|check|check-.*|clippy|clippy-.*|lint|fmt|fmt-check|dev|ci|pre-commit)$"
    group[++n] = "Merge Gates";          pat[n] = "^(verify|verify-clean|verify-fmt|verify-clippy.*|verify-test.*|verify-rocm.*)$"
    group[++n] = "Repository Checks";    pat[n] = "^verify-.*$"
    group[++n] = "Benchmark Targets";    pat[n] = "^(bench|bench-.*|engine-parity)$"
    group[++n] = "Help & Documentation"; pat[n] = "^(help|help-.*|doc|doc-.*|docs-.*|info)$"
    group[++n] = "Webpage Targets";      pat[n] = "^webpage-.*$"
    group[++n] = "Maintenance Targets";  pat[n] = "^(update|tree|outdated|bloat|bump-version|reports-index.*)$"
    group[++n] = "Utility Targets";      pat[n] = "^(clean|clean-.*|install|uninstall)$"
    group[++n] = "Shortcuts";            pat[n] = "^[a-z]$"
    group[++n] = "Other Targets";        pat[n] = ""
}

/^[a-zA-Z0-9_.-]+:.*## / {
    name = $0
    sub(/:.*/, "", name)
    if (name in seen) next
    seen[name] = 1
    desc = $0
    sub(/^[^#]*## /, "", desc)
    for (g = 1; g <= n; g++) {
        if (pat[g] == "" || name ~ pat[g]) {
            lines[g] = lines[g] sprintf("  %s%-34s%s %s\n", cyan, name, reset, desc)
            break
        }
    }
}

END {
    for (g = 1; g <= n; g++) {
        if (lines[g] == "") continue
        printf "%s%s:%s\n%s\n", bold, group[g], reset, lines[g]
    }
}
