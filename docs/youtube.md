# YouTube

Wireline can follow YouTube channels and watch playlists that you save videos to. It reads each
video's captions, so scoring, briefs, to-dos and the wiki work from what was said in the video, not
only from its title.

- **Followed channels**: new uploads from the channels you list. They are scored like any other
  source.
- **Saved playlists**: every video in a playlist you name counts as a deliberate save, like an X
  bookmark. Saves are always shown and get a full write-up. A good setup is one public or
  unlisted playlist (for example "Wireline") that you add videos to from the YouTube app.

## What you need

- Nothing extra to follow channels: Wireline reads YouTube's public channel feeds. No API key and
  no Google account are needed.
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) for transcripts and complete playlists. Install it
  with `pipx install yt-dlp` (or `python3 -m pip install --user yt-dlp`) so that `yt-dlp` is on
  your `PATH`. Keep it up to date (`pipx upgrade yt-dlp`): YouTube changes often, and old versions
  stop working.

Without yt-dlp, videos still come in with their title and description, and the collect log says
how to install it. If you install yt-dlp within three days, those videos get their transcripts
added.

## Configure

Add a `youtube` section to `configs/sources.json` (copy `configs/sources.example.json` if you
don't have that file yet):

```json
"youtube": {
  "enabled": true,
  "channels": [
    {"channel": "@3blue1brown"},
    {"channel": "https://www.youtube.com/channel/UCHnyfMqiRRG1u-2MsSQLbXA"}
  ],
  "playlists": [
    {"playlist": "https://www.youtube.com/playlist?list=PL...", "name": "Wireline"}
  ]
}
```

A channel can be an `@handle`, a channel URL, or a `UC…` channel id. Wireline looks up a handle's
channel id once and remembers it. A playlist is its URL (any link containing `list=`) or its id.
The playlist must be public or unlisted; private playlists, Watch Later and Liked videos can't be
read.

Optional settings in the same section:

| Setting | Default | What it does |
| --- | --- | --- |
| `include_shorts` | `false` | Also take Shorts from followed channels. |
| `max_new_saves_per_run` | `25` | New playlist videos taken per run; the rest wait for later runs. Channel uploads are not capped. |
| `max_transcripts_per_run` | `10` | Transcripts fetched per run. `0` fetches none. |
| `transcript_pause_seconds` | `5` | Pause between two transcript fetches. |
| `transcript_max_attempts` | `3` | Runs that may fail to fetch a transcript before the video goes in without one. |
| `pending_days` | `3` | Days a video may wait for its transcript before it goes in without one. |
| `text_max_chars` | `40000` | Longest description plus transcript stored per video. Longer text is cut. |
| `sub_langs` | `"en.*"` | Caption languages to fetch, in yt-dlp's `--sub-langs` format (for example `"de.*,en.*"`). |
| `ytdlp_timeout_seconds` | `120` | Longest a single yt-dlp call may take. |

## How it works

Each collect run:

1. Reads each followed channel's feed and keeps uploads published within the collect window
   (24 hours by default).
2. Lists each playlist. With yt-dlp it lists the whole playlist. Without it, Wireline reads the
   playlist feed, which only shows the **first 15 videos**. If you go without yt-dlp, set the
   playlist to add new videos to the top (in the playlist's settings on YouTube). The first run
   takes every video already in the playlist, `max_new_saves_per_run` at a time.
3. Fetches captions with yt-dlp, for saves first. It only downloads the captions and the video's
   details, never the video. Uploaded captions are preferred over automatic ones.
4. Adds each video once its transcript is in, so it is scored and briefed with the transcript. A
   video without captions goes in right away with its title and description.

Full transcripts are kept in `state/youtube/transcripts/<video_id>.json`. The stored item holds
the description and transcript as text, cut at `text_max_chars`. Videos waiting for a transcript
are listed in `state/youtube/queue.json`.

## Rate limits (HTTP 429)

YouTube limits how often one IP address may fetch captions. Home connections rarely hit the limit
at these volumes; servers and VPNs hit it more often. When YouTube refuses with HTTP 429, or asks
yt-dlp to confirm it isn't a bot, Wireline stops fetching transcripts for that run, notes it in
the collect log, and tries again on the next run. It never retries in a loop. Videos wait up to
`pending_days`, then go in without a transcript.

If you see the 429 note run after run:

- Update yt-dlp first.
- Lower `max_transcripts_per_run` and raise `transcript_pause_seconds`.
- Give yt-dlp cookies from a browser where you are signed in to YouTube. Export them as a
  Netscape-format `cookies.txt` (see yt-dlp's
  [FAQ](https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp)), and set
  `YOUTUBE_COOKIES_FILE=/path/to/cookies.txt` in `configs/settings.env` (it is a path, not a
  secret). A throwaway account is safer: YouTube may flag accounts used for automated access.
  Keep the cookies file itself private; it signs in as you.
- Run Wireline from a connection YouTube doesn't limit, such as a home connection rather than a
  data-centre server.

## Privacy

Wireline only reads from YouTube: it never signs in unless you give it cookies, and it never likes,
subscribes or changes your playlists. Transcripts are stored on your machine. Like every other
source, a video's title, description and transcript are sent only to the model you configured for
scoring, briefs and the wiki.
