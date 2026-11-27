# Deploying to the Hermes server

Hope runs in the Hermes container on a Hostinger VPS. Paths below are inside
that container (Hostinger → VPS → Hermes Agent → **App terminal**). Run
everything as root, then hand files to the `hermes` user, because Hermes and
its cron jobs run as `hermes`; root-owned data files are read-only to them.

## 0. Get the code

```bash
cd /opt/data/repos/hope-hermes-agent && git pull
```

## 1. Optional: semantic search (embeddings)

Without this, every skill still works with keyword (BM25) search.

```bash
python3 -m venv /opt/data/venvs/hope-rag
/opt/data/venvs/hope-rag/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/opt/data/venvs/hope-rag/bin/pip install -r /opt/data/repos/hope-hermes-agent/requirements.txt
chown -R hermes:hermes /opt/data/venvs/hope-rag
```

The CPU-only torch wheel avoids a ~2 GB CUDA download the VPS can't use.

## 2. Job discovery (update)

```bash
cp /opt/data/repos/hope-hermes-agent/skills/job-discovery/scripts/*.py /opt/data/skills/productivity/job-discovery/scripts/
hermes cron edit 21b5b27b346a     # schedule must be: 30 12,13 * * 1-5
```

Add `"australia", "mexico", "argentina"` to `blocked_location_terms` in the
server's `config.json` if they aren't there.

## 3. Prior-Art Radar

```bash
mkdir -p /opt/data/skills/research
cp -r /opt/data/repos/hope-hermes-agent/skills/prior-art-radar /opt/data/skills/research/
# put your private config.json (method claims + queries) in that folder, then:
chown -R hermes:hermes /opt/data/skills/research/prior-art-radar
su -s /bin/sh hermes -c "cd /opt/data/skills/research/prior-art-radar && /opt/data/venvs/hope-rag/bin/python scripts/radar.py --dry-run"
```

(Use `python3` instead of the venv path if you skipped step 1.)

Schedule it: copy `deploy/prior_art_radar_weekly.py` to `/opt/data/scripts/`,
then ask Hope on Telegram: *"Every Monday at 14:00 UTC, run the script
prior_art_radar_weekly.py in no-agent mode and send me its output."* Check it
with `hermes cron list`.

## 4. Time-aware memory

```bash
cp -r /opt/data/repos/hope-hermes-agent/skills/memory /opt/data/skills/productivity/time-aware-memory
chown -R hermes:hermes /opt/data/skills/productivity/time-aware-memory
su -s /bin/sh hermes -c "cd /opt/data/skills/productivity/time-aware-memory && python3 scripts/memory.py list"
```

Start a new Telegram chat (`/new`) so Hope loads the new skills.

## 5. Hope-mini (after training)

See `hope-mini/README.md`. Run `llama-server` on port 8081 and
`hope-mini/router.py serve --port 8090` inside the container, then point a
Hermes custom provider at `http://127.0.0.1:8090/v1`. Keep the OpenRouter
provider as the fallback the router uses.

## Checks after any change

```bash
hermes status                 # gateway running, provider openrouter
hermes cron list              # every job "ok", job discovery at 30 12,13 * * 1-5
tail -20 /opt/data/logs/gateways/default/current
```
