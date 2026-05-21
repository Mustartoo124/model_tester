# Proxy Configuration Guide

This guide covers how to set up proxy for common development tasks in this environment.

## Proxy Addresses

| Proxy | Address | Status |
|---|---|---|
| `wsl-proxy:3129` | `http://wsl-proxy:3129` | **Working** (use this for external internet) |
| `localhost:3128` | `http://localhost:3128` | Broken — returns 502 for HTTPS CONNECT |

> **Rule of thumb:** Always use `wsl-proxy:3129` for anything going to the public internet.

The following are already set in the shell environment (`~/.bashrc`):
```
http_proxy=http://localhost:3128        # broken for HTTPS
https_proxy=http://localhost:3128       # broken for HTTPS
HTTP_PROXY=http://wsl-proxy:3129
HTTPS_PROXY=http://wsl-proxy:3129
no_proxy=localhost,127.0.0.1,127.*,172.*,192.168.*,10.*,169.254.169.254
GH_TOKEN=<your github token>
```

Because lowercase `https_proxy` takes precedence in most tools, **always explicitly override** with `wsl-proxy:3129` or use git-level config.

---

## Git

### One-time global setup (already done)
```bash
git config --global http.https://github.com.proxy http://wsl-proxy:3129
```

### For a new GitHub repo, store credentials with path scoping
> Required because `useHttpPath = true` is set in `~/.gitconfig`

```bash
echo "protocol=https
host=github.com
path=Mustartoo124/<REPO_NAME>.git
username=Mustartoo124
password=$GH_TOKEN" | git credential approve
```

Then `git push` / `git pull` will work without re-entering credentials.

### Clone a new repo
```bash
https_proxy=http://wsl-proxy:3129 git clone https://github.com/Mustartoo124/<REPO>.git
```

---

## pip / Python packages

```bash
pip install <package> --proxy http://wsl-proxy:3129

# Or set for the whole session:
export https_proxy=http://wsl-proxy:3129
pip install <package>
```

To persist in `pip.conf`:
```bash
mkdir -p ~/.config/pip
cat >> ~/.config/pip/pip.conf << 'EOF'
[global]
proxy = http://wsl-proxy:3129
EOF
```

---

## npm / Node.js

```bash
npm config set proxy http://wsl-proxy:3129
npm config set https-proxy http://wsl-proxy:3129
```

To undo: `npm config delete proxy && npm config delete https-proxy`

---

## curl / wget

```bash
# curl
curl --proxy http://wsl-proxy:3129 https://example.com

# wget
wget -e use_proxy=yes -e https_proxy=http://wsl-proxy:3129 https://example.com
```

---

## Docker

```bash
# Pull images
sudo HTTP_PROXY=http://wsl-proxy:3129 HTTPS_PROXY=http://wsl-proxy:3129 docker pull <image>

# Or configure in /etc/systemd/system/docker.service.d/http-proxy.conf:
sudo mkdir -p /etc/systemd/system/docker.service.d
sudo tee /etc/systemd/system/docker.service.d/http-proxy.conf << 'EOF'
[Service]
Environment="HTTP_PROXY=http://wsl-proxy:3129"
Environment="HTTPS_PROXY=http://wsl-proxy:3129"
Environment="NO_PROXY=localhost,127.0.0.1,*.bosch.com"
EOF
sudo systemctl daemon-reload && sudo systemctl restart docker
```

---

## apt (system packages)

```bash
sudo https_proxy=http://wsl-proxy:3129 apt install <package>

# Or persist in /etc/apt/apt.conf.d/proxy.conf:
echo 'Acquire::https::Proxy "http://wsl-proxy:3129";' | sudo tee /etc/apt/apt.conf.d/proxy.conf
echo 'Acquire::http::Proxy "http://wsl-proxy:3129";' | sudo tee -a /etc/apt/apt.conf.d/proxy.conf
```

---

## Hugging Face / model downloads

```bash
https_proxy=http://wsl-proxy:3129 huggingface-cli download <model>

# Or in Python:
import os
os.environ["https_proxy"] = "http://wsl-proxy:3129"
from huggingface_hub import snapshot_download
```

---

## Quick test — check proxy is working

```bash
curl --proxy http://wsl-proxy:3129 -s https://api.github.com/zen
# Should return a GitHub wisdom string, not an error
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `502 from proxy after CONNECT` | `localhost:3128` is broken for HTTPS | Override with `wsl-proxy:3129` explicitly |
| `403` on git push | Wrong GitHub account credentials cached | Re-run `git credential approve` with correct token and path |
| Tool ignores `HTTPS_PROXY` but uses `https_proxy` | lowercase env var takes precedence | `export https_proxy=http://wsl-proxy:3129` before the command |
| Download hangs / times out | No proxy set, direct internet blocked | Add `--proxy http://wsl-proxy:3129` to the command |
