---
name: debug-frontend-with-ui-display
description: Set up browser-visible frontend debugging on headless servers with Playwright BrowserServer, Chromium CDP, an optional screenshot monitor, or optional Xvfb/noVNC. Use when Codex needs to debug a frontend UI remotely, watch Playwright actions, expose a browser debugging endpoint, connect Playwright CLI/Test to a remote browser, or document/deploy headless browser display workflows without fixed ports or project-specific paths.
---

# Debug Frontend With UI Display

## Goal

Create or document a reusable workflow for observing and controlling a frontend browser session on a headless server. Prefer a no-sudo lightweight setup first:

1. Start the frontend dev server.
2. Start a Playwright BrowserServer for Playwright Test/CLI connections.
3. Start Chromium with a CDP endpoint for DevTools and monitor scripts.
4. Optionally serve a lightweight screenshot monitor web UI that reads the same Chromium page through CDP.

Use full `Xvfb + window manager + VNC + noVNC` only when the user specifically needs a real headed browser window, `playwright codegen`, `playwright open`, or desktop-level interaction.

## Non-Negotiables

- Do not hardcode ports. Allocate free ports dynamically or require explicit env vars from the user.
- Do not bind debug ports to public interfaces by default. Bind to `127.0.0.1`; tell the user to use SSH tunnels for remote access.
- Do not assume project paths, package manager, dev command, framework, or target URL. Discover them from the current repo or ask only if discovery fails.
- Do not call `browser.close()` on a shared CDP/BrowserServer instance unless the user intends to stop that browser.
- Keep generated scripts project-local or `/tmp` scoped, and make every path/port configurable via env vars.

## Workflow

### 1. Discover Context

Identify the likely frontend root and dev command:

- Inspect `package.json`, lockfiles, Vite/Next/Nuxt/Svelte/Astro configs, and existing docs.
- Prefer existing scripts such as `dev`, `dev:web`, `start`, or documented tmux commands.
- Detect existing localhost servers before starting a new one.
- Record the final target URL as `TARGET_URL`; do not assume a conventional port.

Useful discovery commands:

```bash
rg --files -g 'package.json' -g 'vite.config.*' -g 'next.config.*' -g 'nuxt.config.*' -g 'astro.config.*'
ss -ltnp
```

### 2. Allocate Ports Dynamically

Use a helper like this in shell scripts:

```bash
pick_port() {
  python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}

export PW_WS_HOST="${PW_WS_HOST:-127.0.0.1}"
export PW_WS_PORT="${PW_WS_PORT:-$(pick_port)}"
export PW_WS_PATH="${PW_WS_PATH:-/pw-browser-${USER:-user}-$(date +%s)-$RANDOM}"
export PW_CDP_HOST="${PW_CDP_HOST:-127.0.0.1}"
export PW_CDP_PORT="${PW_CDP_PORT:-$(pick_port)}"
export PW_MONITOR_HOST="${PW_MONITOR_HOST:-127.0.0.1}"
export PW_MONITOR_PORT="${PW_MONITOR_PORT:-$(pick_port)}"
```

When reporting results, print the actual resolved values:

```text
Playwright WS endpoint: ws://<PW_WS_HOST>:<PW_WS_PORT><PW_WS_PATH>
Chromium CDP endpoint: http://<PW_CDP_HOST>:<PW_CDP_PORT>
Monitor UI: http://<PW_MONITOR_HOST>:<PW_MONITOR_PORT>
```

For a remote user, provide an SSH tunnel using those resolved ports:

```bash
ssh \
  -L <local_monitor_port>:127.0.0.1:<PW_MONITOR_PORT> \
  -L <local_cdp_port>:127.0.0.1:<PW_CDP_PORT> \
  -L <local_ws_port>:127.0.0.1:<PW_WS_PORT> \
  <user>@<server>
```

### 3. Start the Frontend Server

Use the discovered frontend command. Prefer tmux for long-running servers:

```bash
tmux new-session -d -s <frontend_session> -c <frontend_root> '<dev_command>'
```

Verify the target URL before moving on:

```bash
python3 - <<'PY'
import os, urllib.request
url = os.environ["TARGET_URL"]
with urllib.request.urlopen(url, timeout=5) as r:
    print(r.status, r.url)
PY
```

### 4. Start BrowserServer + CDP

Create a temporary Playwright launch config from env vars. Use the repo's installed Playwright if present; otherwise install Playwright in the project only after confirming with the user.

```js
// launch-config template
module.exports = {
  headless: process.env.PW_HEADLESS !== 'false',
  host: process.env.PW_WS_HOST,
  port: Number(process.env.PW_WS_PORT),
  wsPath: process.env.PW_WS_PATH,
  chromiumSandbox: false,
  args: [
    `--remote-debugging-address=${process.env.PW_CDP_HOST}`,
    `--remote-debugging-port=${process.env.PW_CDP_PORT}`,
    '--disable-gpu',
    '--disable-dev-shm-usage',
    '--no-first-run',
    '--no-default-browser-check',
  ],
};
```

Launch in tmux:

```bash
tmux new-session -d -s <browser_session> -c <project_root> \
  'npx playwright launch-server --browser chromium --config <config_json_or_js> > <log_path> 2>&1'
```

Validate both endpoints:

```bash
python3 - <<'PY'
import os, urllib.request
cdp = f"http://{os.environ['PW_CDP_HOST']}:{os.environ['PW_CDP_PORT']}/json/version"
with urllib.request.urlopen(cdp, timeout=5) as r:
    print("CDP", r.status)
PY

grep -E '^ws://' <log_path>
```

### 5. Add a Lightweight Monitor When Needed

If the user wants a browser-accessible UI but no full desktop is available, create a small HTTP server that:

- Connects to `PW_CDP_ENDPOINT`.
- Serves `/` with an HTML page.
- Serves `/state` with current title, URL, and viewport.
- Serves `/screenshot.png` with `page.screenshot()`.
- Optionally supports `/navigate`, `/reload`, and `/click`.

Keep the monitor generic:

- Read `PW_CDP_ENDPOINT`, `PW_MONITOR_HOST`, and `PW_MONITOR_PORT` from env vars.
- Do not assume a target frontend URL.
- Print the final monitor URL.
- Run it in a tmux session.

### 6. Connect Playwright Test/CLI

For Playwright Test, generate or modify a config to read the BrowserServer endpoint from env:

```js
const { defineConfig } = require('playwright/test');

const wsEndpoint = process.env.PW_TEST_CONNECT_WS_ENDPOINT;
if (!wsEndpoint) {
  throw new Error('Set PW_TEST_CONNECT_WS_ENDPOINT to the BrowserServer ws endpoint.');
}

module.exports = defineConfig({
  workers: 1,
  use: {
    connectOptions: { wsEndpoint },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
});
```

Run tests:

```bash
PW_TEST_CONNECT_WS_ENDPOINT="<resolved_ws_endpoint>" \
  npx playwright test --config <remote_config>
```

For one-off CDP probes:

```js
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.connectOverCDP(process.env.PW_CDP_ENDPOINT);
  const context = browser.contexts()[0] || await browser.newContext();
  const page = context.pages()[0] || await context.newPage();
  await page.goto(process.env.TARGET_URL);
  console.log(await page.title());
  // Let the process exit or close only resources you created.
})();
```

### 7. Use Full noVNC Only for Real Headed Windows

Use full desktop display when the user needs:

- `npx playwright codegen`
- `npx playwright open`
- `npx playwright test --headed`
- Real browser window chrome, keyboard input, drag/drop, or desktop-level interaction

Required components usually include:

```bash
sudo apt-get update
sudo apt-get install -y xvfb openbox x11vnc novnc websockify dbus-x11
```

Still avoid fixed ports. Pick a free VNC port and a free noVNC port with `pick_port`, and choose an unused display number by checking `/tmp/.X11-unix`.

Run headed commands with the chosen display:

```bash
DISPLAY=:<display_number> npx playwright codegen "$TARGET_URL"
DISPLAY=:<display_number> npx playwright test --headed
```

## Validation Checklist

- The frontend target URL responds.
- BrowserServer prints a `ws://...` endpoint.
- CDP `/json/version` responds.
- If monitor is enabled, `/state` and `/screenshot.png` respond.
- A Playwright smoke test can connect via `PW_TEST_CONNECT_WS_ENDPOINT`.
- All printed commands use resolved env vars, not hardcoded project paths or fixed ports.
- The final answer includes start, use, stop, and SSH tunnel commands with the actual dynamically chosen values.

## Common Caveats

- `playwright open` and `playwright codegen` often cannot attach to an existing CDP browser from the CLI. Use BrowserServer with Playwright Test, a custom CDP script, or full noVNC for headed CLI workflows.
- Browser debugging ports are powerful. Treat them as remote-control endpoints and keep them loopback-only unless protected by SSH/VPN/firewall.
- If downloads are needed, keep them explicit and report what will be installed. Prefer project-local dependencies over system packages when the lightweight setup is sufficient.
