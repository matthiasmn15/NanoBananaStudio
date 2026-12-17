# Nano Banana 3 Studio

Lokale HTML-Studio-Oberfläche und CLI für **Google Gemini Nano Banana 3** (`gemini-nano-banana-3`) über die Gemini Interactions API (`v1beta`).

## Features

- **Alle 6 Nano Banana 3 Modi** (1:1 über [`nb3.py`](nb3.py)):
  - **Generate** – Text-to-Image (`1K` / `2K` / `4K` / `8K`), native Alpha-Transparenz, bis zu 14 Referenzbilder, Multi-Turn (`previous_interaction_id`).
  - **Edit & Mask** – Bildbearbeitung mit **automatischer Objekterkennung** (`gemini-4-hydrogen` Bounding Boxes + RGBA-nativer Soft-Mask), eigenem Rahmen-Ziehen oder **interaktivem Pinsel-Masken-Editor** (Hard-Mask).
  - **SVG** – Editierbare, geschichtete SVGs (`svg_layering`) inklusive PNG-Vorschau und SVG-Code-Inspektor.
  - **Layers** – Zerlegung in 3–6 transparente, deckungsgleiche PNG-Layer mit interaktivem Layer-Stack (Sichtbarkeit & Deckkraft).
  - **Upscale** – Direktes Upscaling von 1–14 Bildern auf `2K`, `4K` oder `8K`.
  - **Perceive** – Dichte Visual-Perception-Maps (`segmentation`, `depth`, `normals`).
- **Visuelle Analyse & Nachbearbeitung**:
  - **Vorher / Nachher-Slider**, **Nebeneinander-Ansicht**, **Zoom & Pan** (`25 % – 1000 %`).
  - **🔥 Diff-Heatmap** (RGB + Alpha, nur RGB, nur Alpha) mit Live-Pixel-Delta-Inspektor.
  - **✨ Live Kanten-Defringe** (White-Matte-Entfernung, Farb-Nachziehen für spitze Ecken, optionaler Choke – lokal im Browser ohne API-Kosten).
  - Transparente, einzeln abschaltbare lokale Studio-Nachbearbeitung + **Thought-Summary**-Anzeige.
- **Verlauf & Verbrauchs-Tracking**:
  - Persistenter Verlauf (`out/nb3/_history/`) mit 1-Klick-Reload von Prompt, Einstellungen & Referenzbildern.
  - **💳 Credits & Verbrauch** (Token-Tracking via `interaction.usage`, geschätzte Kosten in USD/EUR).

## Voraussetzungen

- [uv](https://docs.astral.sh/uv/) (installiert Python >= 3.11 sowie `google-genai>=3.8.0` und `pillow>=10.0.0` automatisch via PEP 723 Script-Header)
- Umgebungsvariable `GEMINI_API_KEY` (Paid Tier für `gemini-nano-banana-3`)

## Schnellstart

```powershell
# Umgebungsvariable setzen (falls noch nicht global gesetzt)
$env:GEMINI_API_KEY = "DEIN_API_KEY"

# Studio starten & im Browser öffnen (http://127.0.0.1:8765)
uv run nb3_studio.py --open
```

Unter Windows genügt auch ein Doppelklick auf `start_studio.bat`.

### CLI-Nutzung (`nb3.py`)

```powershell
uv run nb3.py generate "Minimalistischer Kompass" -s 2K -b transparent
uv run nb3.py svg "Isometrische Infografik" -s 2K --thinking high
uv run nb3.py layers -i bild.png -n 4
uv run nb3.py upscale -i bild.png -s 4K
```

## Projektstruktur

- `nb3.py` – Kompaktes CLI-Tool & API-Request-Builder für Nano Banana 3
- `nb3_studio.py` – Lokaler Python-HTTP-Server (nur Stdlib + `nb3.py`), History & Billing-API
- `studio.html` – Selbstständige HTML/CSS/JS Studio-Oberfläche
- `start_studio.bat` – Windows-Starter
- `out/` – Lokale Ausgaben, Uploads, Verlauf & Billing (per `.gitignore` ausgeschlossen)
