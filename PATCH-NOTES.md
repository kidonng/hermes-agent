# Patch Notes For Future Main-Branch Merges

This branch carries four imported PRs plus one local follow-up fix on top of `main`.
The point of this file is not to restate every diff. It records the branch-specific
decisions and conflict hotspots that matter when reconciling future upstream changes.

## Imported PRs

### PR #5838

- Branch commit: `3b5f9456` (`feat(memory): add sync_recall option for current-turn relevance`)
- Effective behavior:
  - Adds `MemoryProvider.recall_sync()` and `MemoryManager.recall_sync_all()`.
  - Lets `run_agent.py` fetch external memory synchronously for the current turn when
    `memory.sync_recall` is enabled.
- Merge risk:
  - Any future upstream refactor around external memory prefetch/sync in `run_agent.py`
    must preserve both async prefetch and sync recall paths.
  - Watch for interface changes in `agent/memory_provider.py` and
    `agent/memory_manager.py`.

### PR #6290

- Branch commits:
  - `474802b0` (`feat(hindsight): add retain metadata and transcript labels`)
  - `80d10cc2` (`feat(hindsight): thread gateway context into retain metadata`)
- Effective behavior kept from the PR:
  - Hindsight retain payloads now include richer metadata: platform, user, chat,
    thread, agent identity, retain source, retain tags, and transcript labels.
  - Gateway/agent runtime fields are threaded into Hindsight retain calls.
- Important merge note:
  - This PR was not taken verbatim. Only the reviewed/accepted metadata-enrichment
    scope was kept.
  - The original Hindsight document-topology changes from the PR were intentionally
    not kept; those concerns were superseded by PR #6654.
  - The runtime threading had to be adapted locally because the current gateway uses
    `gateway/session_context.py` contextvars, not the older `os.environ` flow assumed
    by the original PR.
- Merge risk:
  - Expect conflicts anywhere upstream touches session metadata plumbing in
    `gateway/run.py`, `gateway/session_context.py`, `run_agent.py`, or Hindsight
    retain payload construction.

### PR #6654

- Branch commits:
  - `368072c3` (`fix(hindsight): scope document_id per process to avoid resume overwrite (#6602)`)
  - `1e9d1bbc` (`feat(hindsight): optional bank_id_template for per-agent / per-user banks`)
- Effective behavior:
  - Hindsight `document_id` is scoped per process lifetime, so resuming an old session
    does not overwrite previously retained content.
  - `bank_id_template` allows per-agent, per-user, per-workspace, or per-session bank
    selection.
  - Session lineage tags (`session:<id>`, `parent:<id>`) are part of the current branch behavior.
- Important merge note:
  - This branch treats PR #6654 as the canonical fix for the old Hindsight resume/
    overwrite problem.
  - If upstream reintroduces older document layout logic from #6290, prefer this
    branch's per-process `document_id` behavior unless upstream clearly supersedes it.
- Merge risk:
  - Conflicts are most likely around Hindsight initialization, bank resolution, and
    document-id lifecycle in `plugins/memory/hindsight/__init__.py`.

### PR #7435

- Branch commit: `3c2f8cbc` (`fix(hindsight): restart daemon after idle timeout shutdown`)
- Effective behavior:
  - Embedded/local Hindsight clients are health-checked and restarted after idle-timeout
    shutdown instead of leaving the provider wedged.
- Merge risk:
  - If upstream changes Hindsight client creation or health checks, preserve the
    restart-on-idle-timeout path in `_get_client()`.

## Upstream Main Alignment

### Upstream commit `cac61781`

- Commit: `cac6178104f9dc9c3327454fc0af022f19752dd4`
  (`fix(gateway): propagate user identity through process watcher pipeline`)
- Current branch status:
  - The branch now already carries the upstream watcher user-identity propagation for
    `notify_on_complete` / `check_interval` flows and the non-internal `user_id is None`
    drop guard in `gateway/run.py`.
  - `gateway/session_context.py` and `GatewayRunner._set_session_env()` were normalized
    to keep the upstream `thread_id -> user_id -> user_name` ordering while preserving
    this branch's extra `chat_type` field. This was done specifically to reduce the risk
    of future auto-merges double-inserting the user context definitions.
- Merge risk:
  - If upstream touches `gateway/session_context.py`, `gateway/run.py`,
    `tools/terminal_tool.py`, or `tools/process_registry.py` again, preserve both the
    watcher user-identity threading and the normalized helper ordering.

## Local Follow-Up Fix

### Live Session Switch Fix (issue #6672)

- Branch commit: `052cd0b1` (`fix(memory): notify providers on live session switches`)
- Effective behavior:
  - Memory providers now receive an explicit live-session-switch notification instead
    of assuming the agent process restarts whenever the session ID changes.
  - `run_agent.py` now routes external memory prefetch, sync, and queued prefetch with
    the current `session_id`.
  - CLI `/new`, `/resume`, and `/branch` call the same notification path used by the agent.
  - Context-compression session splits also notify providers.
  - Hindsight resets session-scoped state on live switches, recomputes `document_id`
    and bank selection, and drops stale async prefetch results from older sessions.
- Important merge note:
  - This is the local glue that makes the imported Hindsight changes stable under
    real in-process session switching. Without it, `/resume`, `/branch`, `/new`, and
    compression-created child sessions can leak stale Hindsight state.
- Merge risk:
  - Watch these files carefully if upstream changes them:
    - `agent/memory_provider.py`
    - `agent/memory_manager.py`
    - `run_agent.py`
    - `cli.py`
    - `plugins/memory/hindsight/__init__.py`

### Hindsight Embedded Lifecycle Follow-Up

- Branch commits:
  - Pending in this branch: embedded/local Hindsight lifecycle fixes after PR #7435
- Effective behavior:
  - Embedded startup is now coordinated per profile inside the Hermes process instead of
    letting multiple provider instances race daemon creation.
  - Hermes writes the embedded profile `.env`, applies startup env overrides from the
    parent process, and forces the configured daemon startup timeout before creating or
    restarting the embedded client.
  - Shared embedded clients are reused per profile, stale embedded PostgreSQL instances
    are cleaned up before retry, and provider shutdown no longer closes a shared client
    from an arbitrary instance.
  - After daemon idle-timeout shutdown, Hermes now re-arms the cached `HindsightEmbedded`
    object by clearing stale `_started` / `_client` state before calling `_ensure_started()`.
    This fixes the false-positive "restarted successfully" path where the daemon stayed down.
- Important merge note:
  - PR #7435's restart-on-idle-timeout behavior was not sufficient on its own for the
    current branch. The shared embedded-client path needed additional local lifecycle
    coordination so post-idle restarts and startup retries are real, not just log messages.
  - Preserve the parent-process env propagation path. The upstream embedded manager still
    reads a narrow set of profile/env inputs during daemon launch, so dropping the local
    env/setup glue can silently regress startup behavior.
- Merge risk:
  - Any future upstream change touching embedded client caching, warmup, daemon shutdown,
    or profile env handling in `plugins/memory/hindsight/__init__.py` needs a careful
    re-check of startup, idle-timeout restart, and stale-Postgres recovery behavior.

## Likely Conflict Hotspots

- `plugins/memory/hindsight/__init__.py`
  - This file now combines metadata enrichment, session lineage tags, per-process
    `document_id`, `bank_id_template`, daemon restart logic, embedded lifecycle
    coordination, and live session-switch reset logic.
  - Future upstream merges that touch Hindsight init/prefetch/sync are the highest-risk area.

- `run_agent.py`
  - External-memory behavior is now split between the call loop and helper methods:
    `_notify_memory_session_switch()`, `_prefetch_external_memory()`, and
    `_sync_external_memory_turn()`.
  - Compression-triggered session splits must continue to notify providers.

- `cli.py`
  - `/resume` now resolves against the active `SessionDB` first, then falls back to the
    global helper. This avoids wrong-database lookups in tests and alternate DB paths.
  - `/new`, `/resume`, and `/branch` all need to keep calling the provider session-switch hook.

- `agent/memory_provider.py` and `agent/memory_manager.py`
  - `on_session_switch()` is a new provider lifecycle hook.
  - If upstream changes the provider interface, preserve compatibility with external
    memory plugins that may rely on this hook.

## Merge Checklist

When merging new changes from `main`, verify the following before dropping any branch-specific code:

1. `run_agent.py` still passes the current `session_id` into external memory recall,
   prefetch, sync, and queued prefetch paths.
2. Any session change that happens without restarting the process still triggers
   `MemoryManager.on_session_switch()`.
3. Hindsight still keeps per-process `document_id` behavior and does not regress to
   overwriting retained content on resume.
4. Hindsight still recomputes bank IDs from `bank_id_template` using the current
   session/user/platform context.
5. Gateway context threading still comes from `gateway/session_context.py` and not
   an older global-environment approach.
6. The embedded Hindsight lifecycle path still preserves startup env propagation,
   stale-Postgres cleanup, shared-client coordination, and idle-timeout restart re-arming.
7. Re-run at least this focused test slice:
   - `tests/agent/test_memory_provider.py`
   - `tests/run_agent/test_session_reset_fix.py`
   - `tests/cli/test_cli_new_session.py`
   - `tests/cli/test_branch_command.py`
   - `tests/plugins/memory/test_hindsight_provider.py`

## Intentionally Excluded From Commit

- `package-lock.json` is unrelated local work and should stay out of these merge/fix commits.
