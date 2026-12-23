# Neo architecture (V1)

## Layers

```
 UI (operator surface)        CLI REPL (neo/cli.py)     settings page (neo/web.py, 127.0.0.1)
                                         \                 /
 Core service layer                     NeoService (neo/service.py)
                                rules: budgets, privacy, consent, audit
                                         |
 Capabilities behind small    ChatModel / Embedder (neo/llm.py: Ollama)
 interfaces                   CloudProvider (neo/cloud.py: Null, OpenAI-compatible)
                              KeyStore (neo/keys.py: OS keyring, env fallback)
                                         |
 State                        SQLite + sqlite-vec (neo/db.py, neo/memory.py)
                              consolidation (neo/consolidation.py), file locks (neo/locking.py)
```

- UIs hold no rules. Both of them call `NeoService`, which builds prompts,
  applies the privacy filters, records audits and decides what goes to cloud.
- Credentials stay on the host side. Keys are read from the keyring only when
  the cloud adapter builds its request. They are never passed to UIs or put in
  pages, logs, exports or errors.
- Every risky step needs explicit approval and leaves an audit record: memory
  promotion (pending review), forget (confirmation), cloud calls (preview plus
  y/N). Audit records hold ids and metadata, never content.
- State can be inspected and recovered. Everything lives in one SQLite file
  with a schema version (`PRAGMA user_version`) and ordered migrations. A
  database from a newer Neo is refused without being modified.

## Data model

| Table | Purpose |
|---|---|
| `turns` | Durable log of chat turns (the working tier's source). `consolidated` and `run_id` track consolidation; `derived_private` marks replies generated with private content in context |
| `turn_context` | Which memory ids were in the local prompt that produced an assistant turn (for private-history filtering and forget) |
| `memories` | `tier` episodic/permanent, `status` active/pending, `pinned`, `private`, provenance (`origin`, `session_id`, `source_run_id`, `source_ordinal`, `source_turn_ids`). `UNIQUE(source_run_id, source_ordinal)` makes consolidation writes idempotent |
| `embedding_spaces` | One row per (embedding model, dimension) |
| `embeddings` | float32 vector BLOB per (memory, space), plus the hash of the embedded text |
| `consolidation_runs` | claimed / completed / failed / aborted, with the exact turn ids owned |
| `audit_log` | actor, action, memory id, JSON details (ids and metadata only) |

Vector search is exact k-NN within the *current* space only, so models are
never mixed. If the sqlite-vec extension loads, `vec_distance_cosine` runs in
SQL. If it does not (some Python builds cannot load SQLite extensions), an exact
cosine search runs in Python. `neo status` says which one is active. Vectors are
kept in an ordinary table rather than a `vec0` virtual table so that
`secure_delete` zeroes them on forget.

## Consolidation protocol

1. **Claim** (one transaction): insert a `claimed` run with the exact turn ids
   (split by `consolidation_input` budget), and mark those turns with the run id.
2. **Model**, outside any transaction: the local model returns JSON
   (`summary`, `facts`). The output is parsed defensively: Neo extracts and
   validates the JSON, caps lengths and counts, and drops duplicates.
3. **Commit** (one transaction): check that the run is still `claimed` and every
   turn still exists (a concurrent forget aborts the run), insert the episode
   and the pending candidates, mark the turns consolidated and the run completed.

Runs execute only while holding the OS-level consolidation lock, which is
released automatically when a process dies. So a `claimed` run found while
holding the lock belongs to a dead process, and it is resumed with the same
turns. Failures release the turns. Chat turns take a **shared** activity lock
and consolidation takes it **exclusive**. Idle consolidation never waits for
it; manual `/sleep` waits up to 30 s. A background thread performs idle
checks, so idle consolidation also runs while the REPL is blocked on `input()`.

## Deltas from the design proposal

| Proposal | V1 implementation | Why |
|---|---|---|
| `/sleep` sample only *schedules* consolidation | `/sleep` and `/consolidate` run it **now** | Sample was wrong |
| §5.4 / Decision 4: no public Abacus API, omit preset | **Abacus.AI RouteLLM** preset, preselected; `https://routellm.abacus.ai/v1`, model `route-llm`, editable; not live-tested | Official docs describe an OpenAI-compatible endpoint |
| `ollama_remote`, `anthropic_compat` adapters | Only `null` + one OpenAI-compatible adapter (3 presets) | Keep V1 small |
| `secrets.toml` fallback | **No secrets file.** OS keyring, then environment variables, only when no keyring exists | No plaintext secrets on disk |
| Keys per provider id | Keys **bound to origin** (scheme://host:port) | Changing the base URL never sends a key elsewhere |
| Consent "y / always / n" per session | **y/N every time**, no "always" | Explicit consent per call |
| `neo_audit.jsonl` | `audit_log` table in the database (exported with `export`) | One transactional store; forget and audit stay consistent |
| Optional `--host 0.0.0.0` | No LAN option; 127.0.0.1 only + per-launch token + Host/Origin checks | Proposal's unauthenticated page was a known gap |
| Embedding re-sync deferred to v0.3 | `neo reindex` in V1 | Model changes must be handled safely |
| Per-tier budgets deferred | Budgets for **every** section in V1 | Baseline requirement |
| Private memories excluded from cloud | Also withholds **history turns** generated with private memories in context; consolidation output from such turns inherits `private` | Prevents leaks through conversation history |
| `cloud_sent_to` field on memories | Not added; the audit log records memory ids per cloud call | Avoid duplicate state |

Decision 5 is implemented as recommended: private memories can be used and
promoted locally, and are excluded from cloud.

## Extension seams

- `ChatModel.chat(messages, on_token, json_mode)` and `Embedder.embed(texts)`
  let any local runtime replace Ollama.
- `CloudProvider` (`is_configured`, `complete`, `test_connection`) adds
  providers. Consent, privacy filtering and audit stay in `NeoService`, so a
  provider cannot bypass them.
- `KeyStore` holds credentials, and other secure stores can be added behind it.
- `NeoService` is the only API the UIs use, so another UI can sit on top of it
  without duplicating rules.
- `Consolidator` hooks (`after_claim`, `before_commit`, `in_commit`) are used
  only by crash tests.

V1 has no tools, agents, autonomous actions or computer use.
