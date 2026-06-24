# Braintrance Share

Braintrance Share exports the current visible LichtFeld splat scene to a temporary PLY file, serves it from a one-time localhost URL, and opens Braintrance upload with that URL as a handoff parameter.

<img src="docs/share-panel.png" alt="Share to Braintrance panel in LichtFeld Studio" width="360" />

The local server binds to `127.0.0.1` on an operating-system-assigned free port, so it will not conflict with an existing localhost service on a fixed port.

![Braintrance Share in the LichtFeld Studio plugin marketplace](docs/marketplace-card.png)

## Features

- Adds a Share tab inside LichtFeld Studio.
- Exports only visible splat nodes.
- Opens `braintrance.net/upload` with a temporary, token-protected localhost handoff URL.
- Can optionally include lightweight COLMAP camera metadata (`cameras.txt` and `images.txt`).
- Shows a share prompt after training completes when the host exposes the relevant lifecycle hooks.

## Install

In LichtFeld Studio, open the plugin marketplace and install:

```text
https://github.com/braintrance-net/braintrance-share-lichtfeld-plugin
```

The plugin has no Python package dependencies beyond LichtFeld Studio's plugin runtime.
