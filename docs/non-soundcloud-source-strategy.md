# Non-SoundCloud Source Strategy

Research date: 2026-07-31

## Executive take

There is not a single free, legal SoundCloud replacement that covers discovery, downloadable DJ-ready files, famous-DJ setlists, and playlist export. The stronger product strategy is a provider layer with separate source types:

- Local/user-owned libraries for gig reliability and audio analysis.
- Artist-authorized and open-license catalogs for free discovery/downloads.
- Record-pool and promo-download imports after the user legally downloads tracks.
- Tracklist/reference-set sources for learning DJ sequencing, not for acquiring audio.
- Export targets that do not depend on a streaming platform: CSV, M3U, Rekordbox/Serato-style crate exports, and provider playlists where APIs allow it.

## Free or low-friction catalog sources

| Source | Use it for | API / access | Caveats |
| --- | --- | --- | --- |
| Local audio library | Primary production catalog, BPM/key/cue analysis, reliable gigs | File import plus Serato/Rekordbox/Traktor/Engine exports | Requires the user to own or have rights to the files |
| Audius | SoundCloud-like open catalog, search, playlists, streaming previews | Official SDK/API; free plan lists 10 req/sec and 500k monthly requests | Not a DJ record pool; still verify rights and version metadata |
| Jamendo | Creative Commons and Jamendo-licensed music, downloadable tracks when artists allow it | Official API with track search, tags, stream/download URLs, license includes, and `audiodownload_allowed` | Better for independent/open music than mainstream club edits |
| Internet Archive | Public-domain/CC/netlabel/audio archive discovery | Official advanced search, metadata API, CLI, Python library, file metadata | Catalog is broad and messy; licenses must be checked per item |
| Free Music Archive | Curated royalty-free / Creative Commons discovery | Public site; official API has been shut down | Use manual imports/links, not an API-dependent roadmap |
| ccMixter / dig.ccMixter | Creative Commons remixes, remix-friendly tracks, samples | Query/pool APIs return feeds with media enclosures | License terms vary; many tracks are not commercial-performance safe |
| Freesound | Loops, samples, one-shots, transition tools, texture beds | Official API supports search, descriptors, similarity; original downloads require OAuth2 | Not a full-song DJ catalog; license and attribution tracking are essential |
| Bandcamp | Name-your-price releases, artist direct downloads, promo/download codes | Official API exists for account/sales/merch workflows after approval; public catalog discovery is mostly manual | Best as user-authorized URL/download-code import, not scraping |
| GetMusic / Band.codes | Free Bandcamp-code discovery | Public code-discovery sites | Treat as manual/import-link flows and preserve artist/source attribution |
| Hypeddit/download gates | Free promo downloads from artists/labels | Web flow, often social-gated | Often tied to SoundCloud and not a stable API source |
| Digital DJ Pool and other pools | DJ-ready versions after legal download | Usually subscription web/app; no reliable public APIs | Not free, but industry-standard enough to support imported files and metadata |

## Record pools and file-sharing reality

Record pools are common in DJ practice because they provide DJ-ready intro/outro edits, clean/dirty versions, remixes, acapellas, instrumentals, and current promotional music. Most reputable pools are paid or credentialed, and the music is distributed for DJ/radio/promotional use rather than as an unrestricted public data source. The app should support records acquired from pools through local-file import, but should not scrape pool catalogs or bypass their download systems.

User-shared file systems such as Dropbox, Google Drive, Discord, Telegram, MEGA, and private folders are operationally common, especially for promos and edits. They are also legally mixed. DJ Setlist Studio should allow users to import their own local files and attach provenance, but should not index or recommend unauthorized copyrighted file-sharing links.

## Setlist/reference sources

| Source | Use it for | Access posture | Notes |
| --- | --- | --- | --- |
| MixesDB | DJ set/radio/podcast tracklist references | Community wiki pages; verify API/terms before automation | The site says it does not provide downloads or secret download links. Good reference source, not audio source. |
| 1001Tracklists | High-value reference setlists, charts, DJ support signals | No official public developer API found; manual URL import or partnership preferred | Richest dance-music signal. Avoid scraping as a production dependency. |
| setlist.fm | Concert setlists via official API | Official API, free for non-commercial projects, API key required, attribution URL required | Less DJ-specific, but clean API and useful for artist/live performance context. |
| ListenBrainz | Open listen data, collaborative recommendations, playlist signals | Public data dumps/API; listen data is CC0 | Useful for recommendation priors, not DJ-specific transitions. |
| MusicBrainz | Canonical artist/recording/release metadata | REST API and dumps; core data mostly CC0, supplemental data CC BY-NC-SA | Use for normalization, identifiers, and release/version relationships. |
| Discogs | Release/version/label/remix metadata | Official API with rate limits | Excellent for versions and vinyl/label metadata; not an audio source. |
| YouTube / Mixcloud / radio show pages | Track IDs, chapters, comments, mix context | Use only metadata where terms allow | Do not download/rip audio; user-contributed IDs can be noisy. |

## Handling edits, remixes, bootlegs, and mashups

Do not collapse every title match into a canonical song. Famous-DJ setlists often contain IDs, VIPs, bootlegs, re-drums, intro edits, acapellas over instrumentals, and mashups. Model them explicitly:

```text
SourceRecording
  canonical artist/title identifiers, ISRC/MBID/Discogs IDs where known

TrackVersion
  version title, mix/remix/edit type, clean/explicit, intro/outro, duration, BPM, key,
  audio fingerprint, source provider IDs, license/provenance

PerformanceSegment
  position/timecode in a reference set, one or more TrackVersions,
  relation type: played, w/, vs, acapella, mashup, sample, ID, unknown
```

Matching rules should parse and preserve words like `Extended Mix`, `Original Mix`, `Radio Edit`, `Club Mix`, `VIP`, `Dub`, `Bootleg`, `Mashup`, `Edit`, `Re-Drum`, `Clean`, `Dirty`, `Intro`, `Outro`, `Acapella`, and `Instrumental`. Use title/artist normalization only to generate candidates. Final confidence should combine version text, duration tolerance, local audio fingerprint, BPM/key agreement, source URL, and user confirmation.

## Recommended implementation path

1. Build a `TrackSourceProvider` interface that separates metadata search, downloadable assets, stream/preview URLs, playlists, and license/provenance.
2. Add local library import first: audio files, CSV, M3U, Serato/Rekordbox/Traktor exports. Run Essentia/librosa on files the user controls.
3. Add open catalog providers next: Audius, Jamendo, Internet Archive, ccMixter, and optionally Freesound for samples/loops.
4. Add manual/import-oriented sources for Bandcamp, GetMusic/Band.codes, Hypeddit, and record-pool downloads.
5. Add reference-set import with explicit provenance: MixesDB pages, user-pasted 1001Tracklists/setlist.fm URLs, and manual setlists.
6. Export independently of SoundCloud: CSV, M3U, JSON, Rekordbox/Serato-compatible crates/playlists where feasible.
7. Keep SoundCloud optional. Its current API/app-registration and DJ-software limitations make it a poor foundation for a free-first product.

## Sources

- SoundCloud API guide: https://developers.soundcloud.com/docs/api/guide
- SoundCloud API app registration: https://developers.soundcloud.com/docs/api/register-app
- SoundCloud Serato limitations: https://help.soundcloud.com/hc/en-us/articles/360051732133-Serato-Integration
- Audius SDK/API docs: https://docs.audius.co/sdk/
- Jamendo tracks API: https://developer.jamendo.com/v3.0/tracks
- Internet Archive developer APIs: https://archive.org/developers/index-apis.html
- Internet Archive metadata API: https://archive.org/developers/metadata.html
- Free Music Archive app developers: https://freemusicarchive.org/app-developers
- Freesound API docs: https://freesound.org/docs/api/
- Freesound API resources: https://freesound.org/docs/api/resources_apiv2.html
- MusicBrainz API: https://musicbrainz.org/doc/MusicBrainz_API
- MusicBrainz data license: https://musicbrainz.org/doc/About/Data_License
- AcoustID web service: https://acoustid.org/webservice
- ListenBrainz data: https://listenbrainz.org/data/
- ListenBrainz recommendations: https://listenbrainz.readthedocs.io/en/latest/users/api/recommendation.html
- Discogs developer API: https://www.discogs.com/developers
- MixesDB about: https://www.mixesdb.com/w/MixesDB%3AAbout
- setlist.fm API: https://api.setlist.fm/
- Bandcamp API: https://bandcamp.com/developer
- Bandcamp track/album codes: https://get.bandcamp.help/en/articles/15263072-track-album-code-tutorial
- GetMusic: https://getmusic.fm/
- Hypeddit download gates: https://hypeddit.zendesk.com/hc/en-us/articles/11803413280663-Create-Download-Gates
- Digital DJ Pool FAQ: https://digitaldjpool.com/faq/
- DJcity record-pool overview: https://support.djcity.com/hc/en-us/articles/33594836303508-What-is-DJcity
- BPM Supreme legal-use note: https://support.bpmsupreme.com/hc/en-us/articles/4404134786071-What-is-the-legal-use-of-the-music-provided-on-the-platform
