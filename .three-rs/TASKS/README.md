# `.three-rs/TASKS/` — subagent task specifications

One JSON file per subagent: `agent_01.json` … `agent_50.json`.

Regenerate all 50 from the single source of truth:

```bash
python .three-rs/tools/gen_tasks.py
```

## Schema

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | int | 1..50 |
| `name` | string | Short kebab-case label |
| `crate` | string | Owning crate |
| `wave` | int | 1, 2 or 3 (per the spec's wave allocation) |
| `subwave` | string | `1a`, `1b`, `1c`, `2`, `3` — orchestration staging |
| `status` | string | `pending` \| `running` \| `done` \| `failed` |
| `owned_files` | string[] | **Exclusive** write access — no other agent may touch these |
| `upstream_refs` | string[] | Absolute paths into the Three.js r188 checkout |
| `required_contracts` | string[] | CONTRACTS.md sections / types that must be honored |
| `acceptance_tests` | string[] | Every name must become a passing `#[test]` |
| `estimated_loc` | int | Planned lines of code |
| `depends_on` | int[] | Agent IDs that must land first |
| `notes` | string[] | Three.js edge cases and gotchas |
| `dispatch_prompt` | string | The exact prompt handed to the subagent |

## Ownership invariants

1. `owned_files` sets are **pairwise disjoint** across all 50 agents.
2. `Cargo.toml`, `lib.rs`, `CONTRACTS.md`, `STATE.json`, `JOURNAL.md` are
   owned by the **Orchestrator** (or the crate lead for `lib.rs`).
3. A subagent may only write inside its `owned_files`.
4. A subagent may not change a frozen contract; it must file a
   `CONTRACT-AMENDMENT` entry in `JOURNAL.md` and wait for approval.

## Status lifecycle

```
pending --dispatch--> running --cargo test passes--> done
                          |
                          +-- compile/test failure --> failed --> repair agent
```

The Orchestrator updates `status` after each gate.
