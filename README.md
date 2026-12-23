# Neo (neo-local-companion)

Neo is a local-first companion for the terminal. It chats through a local
[Ollama](https://ollama.com) model and keeps a memory that you can inspect,
edit, review and delete. All of it lives in one SQLite file on your machine.

- **Local by default.** Chat, memory consolidation and embeddings run on your machine.
- **Memory you control.** Three tiers (working, episodic, permanent). Facts the model
  extracts wait in a review queue and are never used until you approve them.
- **Cloud is off by default.** When you turn it on, it is only used for a message
  you send with `/cloud`. You see exactly what will be sent and confirm it every time.

Status: version 0.1.0 (first MVP). Apache-2.0. Python 3.10+.

## Setup

1. Install Ollama and pull the two default models once (Neo never downloads models itself):

   ```sh
   ollama pull mistral:7b          # chat model (about 4 GB)
   ollama pull nomic-embed-text    # embedding model (about 270 MB)
   ```

2. Install Neo (from a checkout):

   ```sh
   python -m venv .venv && . .venv/bin/activate
   pip install .
   neo doctor      # checks Ollama, models, vector backend, key storage
   neo chat
   ```

On first run, `neo chat` checks that Ollama is reachable and both models are
installed. If something is missing, it prints the `ollama pull` commands to run and exits.

### What "offline" means

Once Ollama, the models and Neo's Python packages are installed, Neo needs no
network beyond your local Ollama server (`http://127.0.0.1:11434` by default).
Your conversation only leaves the machine in two cases:

- you point `ollama_host` at another machine (Neo warns you when you do), or
- you explicitly send a `/cloud` message and confirm the preview.

## Configuration

Neo reads `~/.config/neo/config.toml` (`%APPDATA%\neo\config.toml` on Windows;
set `NEO_HOME` to use another directory). The database is `neo.db` in the same
directory. The config file never holds secrets; key-like settings in it are
ignored, with a warning.

```toml
[neo]
chat_model = "mistral:7b"            # e.g. "phi3:mini" on constrained hardware
embedding_model = "nomic-embed-text"
ollama_host = "http://127.0.0.1:11434"
idle_consolidation_minutes = 10.0
context_window = 8192
response_reserve = 1024

[budgets]          # estimated tokens per prompt section
system = 400
pinned = 400
permanent = 600
episodic = 600
history = 2000
user_message = 1500
consolidation_input = 3000

[memory]
permanent_top_k = 5
episodic_top_k = 3

[cloud]
enabled = false
preset = "abacus_routellm"
base_url = "https://routellm.abacus.ai/v1"
model = "route-llm"
```

Every prompt section has its own budget, and the sum of the sections plus the
response reserve must fit in `context_window`. Token counts are conservative
estimates (Neo ships no tokenizer). If a section is over budget, items are
truncated or left out, and Neo tells you which (see `/context`). If your
message is longer than its budget, Neo rejects it: nothing is stored or sent.

## Commands

In `neo chat`, type commands with a leading `/`. In a shell, run `neo <command>`.

| Command | What it does |
|---|---|
| `status` | Memory counts, models, vector backend, cloud state |
| `sleep` / `consolidate` | Consolidate the conversation into memory **now** (local model) |
| `memories [all\|pending\|permanent\|episodic\|pinned\|private]` | List memories |
| `show <id>` | Full text and provenance |
| `edit <id> <text>` | Change a memory (re-embedded locally) |
| `remember <text>` | Add a permanent memory yourself |
| `pin` / `unpin <id>` | Pinned memories are always in the local prompt |
| `private` / `public <id>` | Private memories are never sent to cloud |
| `approve` / `reject <id>` | Review a pending candidate |
| `forget <id>` | Permanently delete a memory and the copies derived from it (asks first; `--yes` skips the question in the shell) |
| `export [path]` | JSON export (no credentials) |
| `audit [n]` | Recent audit records (ids and metadata only) |
| `reindex` | Re-embed after changing the embedding model |
| `purge-transcripts` | Delete stored turns that were already consolidated |
| `/context` (chat only) | Token budget report for the last local prompt |
| `/cloud <message>` (chat only) | Ask the configured cloud provider, with a preview and y/N first |
| `neo settings` | Open the local settings page |
| `neo doctor` | Run setup checks |

### Memory tiers and consolidation

- **Working**: the turns of the current session that fit the history budget. Turns
  are saved to the database as they happen, so a crash loses nothing.
- **Episodic**: short summaries of earlier conversations, written by consolidation.
- **Permanent**: facts about you. Consolidation only *proposes* them as
  **pending** candidates. They are not used in any prompt until you approve
  them (`/memories pending`, `/approve`, `/reject`, `/edit`, or the settings page).
  Every review action goes into the audit log, along with the candidate's provenance.

Consolidation runs when you type `/sleep` or `/consolidate`. It also runs on
its own after `idle_consolidation_minutes` with no chat turn, and that works even
while `neo chat` sits waiting for input. It never starts while a chat turn is in
progress, whether in this process or in another Neo process using the same
database. It is transactional and resumable: if Neo is killed mid-run, the run is
picked up on the next start with the same turns, and nothing is duplicated. If the
model fails or returns unusable output, the conversation is kept and retried later.

### Changing models

The embedding model and its dimension are recorded with every vector, and
vectors from different models are never mixed. After you change
`embedding_model`, older memories cannot be recalled until you run
`neo reindex`. `neo status` shows how many still need it.

## Settings page

`neo settings` starts a small web page on `127.0.0.1` (port 11436, or a free
port if that one is taken). Open the printed link, which carries a one-time
token for that launch. Stop the page with Ctrl+C or the *Stop* button. The page has:

- an overview and status screen,
- the cloud provider settings (preset, base URL, model, enable, API key, test connection),
- a memory browser (view, edit, pin, private, approve/reject, forget),
- the audit log, and
- a JSON export.

Protections: it listens on loopback only (no LAN option in V1), checks the
per-launch token, the Host header (against DNS rebinding) and the Origin header
plus a form token on every change (against CSRF). Changes are POST-only, all
output is HTML-escaped, a strict Content-Security-Policy is set, and nothing
loads from outside.

## Cloud (optional, off by default)

The settings page offers three presets. Picking a preset **never** turns cloud on.

- **Abacus.AI RouteLLM** (preselected): base URL `https://routellm.abacus.ai/v1`
  (editable; enterprise workspaces use `https://<workspace>.abacus.ai/v1`),
  model `route-llm`. It is an OpenAI-compatible model router, documented at
  <https://abacus.ai/help/developer-platform/route-llm/chat-completions/>, and you
  use your own API key. It is a model router, not an agent: it has no memory of
  any assistant and only sees what Neo shows you before sending. **This preset
  has not been live-tested by the Neo project.**
- **OpenAI**: `https://api.openai.com/v1`.
- **Custom OpenAI-compatible**: any endpoint that implements `POST <base>/chat/completions`.

When cloud is enabled, it is still only used when you type `/cloud <message>`. Neo then:

1. shows the provider, host, model, every text section, the memory ids,
   the history turns and an estimated token count;
2. asks `y/N`, every time (V1 has no "always" option);
3. sends exactly what it showed.

What never goes to the cloud: private memories, pending (unreviewed) memories,
and history turns that were generated with a private memory in context (they
are listed as withheld). If the provider fails, Neo shows the error. It never
falls back to the local model on its own, or the other way round. HTTPS is
required (plain http only for 127.0.0.1/localhost), and redirects are never
followed. Consolidation and embeddings always run locally. Each cloud call is
audited with metadata and memory ids only, never content.

### API keys

- Keys are stored in the **OS keyring**: macOS Keychain, Windows Credential
  Manager, or Linux Secret Service (GNOME Keyring or KWallet).
- **If no secure keyring is available** (common on headless Linux, over SSH and
  in containers), Neo will not write a plaintext secrets file. Set
  `NEO_CLOUD_API_KEY` and `NEO_CLOUD_API_ORIGIN` (for example
  `https://routellm.abacus.ai:443`) in the environment that runs Neo. Keyring
  backends that store secrets in plaintext files are refused.
- A key is **bound to the host it was entered for** (scheme, host and port).
  If you change the base URL to another host, the key is not sent there; you
  have to enter a key for the new host.
- Keys never appear in the config file, the database, logs, exports or error messages.

## Privacy and limitations

- **The database is not encrypted.** Anyone who can read your user files can read
  your memories. Use full-disk encryption. Exports are plaintext JSON too.
- **What forget deletes.** `forget` removes the memory, its vectors, the stored
  conversation turns it came from, turns generated with it in context, and
  unreviewed candidates and episode summaries derived from the same turns.
  Approved permanent memories from the same conversation are listed so you can
  forget them too. SQLite `secure_delete` is on, and the WAL is checkpointed
  after deletions.
- **What forget cannot reach.** Earlier exports, backups, copies synced to cloud
  drives, filesystem or SSD remnants, and anything you already sent to a cloud provider.
- **Stored transcripts.** Consolidated turns stay in the database until you run
  `purge-transcripts` or forget the memories derived from them.
- **The settings page has no password.** It is protected by loopback binding and a
  per-launch token. Other users on the same machine cannot use it without the token.
- **Token counts are estimates.**
- **Windows locking.** Only exclusive file locks are available there, so chat turns
  from two Neo processes on the same database run one at a time.
- **Model quality.** Small local models can write poor summaries or candidates.
  That is why candidates need your approval.

### Keep these out of git

```gitignore
*.db
*.db-wal
*.db-shm
*.lock
neo-export-*.json
.env
secrets.toml
```

## Development

```sh
pip install -e ".[test]"
pytest
```

The tests use a fake chat model, a fake embedder, an in-memory keyring and a
fake OpenAI-compatible server on 127.0.0.1. They never contact a real provider.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

Apache License 2.0. Copyright 2026 Neo contributors. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
