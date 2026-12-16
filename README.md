# OpenPoke 🌴

> **This fork fixes agent overload in OpenPoke.** The router used to see every agent ever created, on every turn, and each agent replayed its whole history. Now the router sees at most 10 agent cards: the 5 that best match the message by meaning, and the 5 used last. Each agent sees its last 10 runs.
> - **Router prompt at 1,000 agents:** −75%, and it no longer grows as agents are added.
> - **Wrong routes on 37 fresh requests at 2 sizes:** 7 → 1 of 74 (`muse-spark-1.3`), 8 → 3 (`claude-sonnet-5-5`).
> - **New tasks sent to an old agent, on unseen look-alike requests:** 12 → 2 of 12.
>
> **Start here: [AGENT_OVERLOAD.md](AGENT_OVERLOAD.md)**. Its §1–4 take 5 minutes. Then [evals/README.md](evals/README.md) for how each number was measured. The rest of this README is upstream's.

OpenPoke is a simplified, open-source take on [Interaction Company’s](https://interaction.co/about) [Poke](https://poke.com/) assistant—built to show how a multi-agent orchestration stack can feel genuinely useful. It keeps the handful of things Poke is great at (email triage, reminders, and persistent agents) while staying easy to spin up locally.

- Multi-agent FastAPI backend that mirrors Poke's interaction/execution split, powered by [OpenRouter](https://openrouter.ai/).
- Gmail tooling via [Composio](https://composio.dev/) for drafting/replying/forwarding without leaving chat.
- Trigger scheduler and background watchers for reminders and "important email" alerts.
- Next.js web UI that proxies everything through the shared `.env`, so plugging in API keys is the only setup.

## Requirements
- Python 3.11+
- Node.js 18+
- npm 9+

## Quickstart
1. **Clone and enter the repo.**
   ```bash
   git clone https://github.com/jhanvi0905/openpoke
   cd openpoke
   ```
2. **Create a shared env file.** Copy the template and open it in your editor:
   ```bash
   cp .env.example .env
   ```
3. **Get your API keys and add them to `.env`:**
   
   **OpenRouter (Required)**
   - Create an account at [openrouter.ai](https://openrouter.ai/)
   - Generate an API key
   - Replace `your_openrouter_api_key_here` with your actual key in `.env`
   - To use another OpenAI-compatible provider, set `OPENROUTER_BASE_URL`, `OPENPOKE_INTERACTION_MODEL` and `OPENPOKE_EXECUTION_MODEL`
   
   **Composio (Required for Gmail)**
   - Sign in at [composio.dev](https://composio.dev/)
   - Create an API key
   - Set up Gmail integration and get your auth config ID
   - Replace `your_composio_api_key_here` and `your_gmail_auth_config_id_here` in `.env`

   **Agent list (Optional)**
   - `ROUTER_ROSTER=shortlist` (default, ADR 3) shows at most 10: the 5 best matches for the message and the 5 agents used last, and lets it search for the rest
   - `ROUTER_ROSTER=full` shows the interaction agent the name of every agent
   - `ROUTER_SEARCH=embedding` (default) finds those matches by meaning, with a local model of about 70 MB downloaded on first use; `bm25` finds them by shared words, and `hybrid` by both. If the model cannot load, BM25 is used
4. **(Required) Create and activate a Python 3.11+ virtualenv:**
   ```bash
   # Ensure you're using Python 3.11+
   python3.12 -m venv .venv
   source .venv/bin/activate
   
   # Verify Python version (should show 3.11+)
   python --version
   ```
   On Windows (PowerShell):
   ```powershell
   # Use Python 3.11+ (adjust path as needed)
   python3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   
   # Verify Python version
   python --version
   ```

5. **Install backend dependencies:**
   ```bash
   pip install -r server/requirements.txt
   ```
6. **Install frontend dependencies:**
   ```bash
   npm install --prefix web
   ```
7. **Start the FastAPI server:**
   ```bash
   python -m server.server --reload
   ```
8. **Start the Next.js app (new terminal):**
   ```bash
   npm run dev --prefix web
   ```
9. **Connect Gmail for email workflows.** With both services running, open [http://localhost:3000](http://localhost:3000), head to *Settings → Gmail*, and complete the Composio OAuth flow. This step is required for email drafting, replies, and the important-email monitor.

The web app proxies API calls to the Python server using the values in `.env`, so keeping both processes running is required for end-to-end flows.

## Project Layout
- `server/` – FastAPI application and agents
- `web/` – Next.js app
- `server/data/` – runtime data (ignored by git)

## License
MIT — see [LICENSE](LICENSE).
