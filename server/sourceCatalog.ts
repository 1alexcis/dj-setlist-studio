import type { CamelotKey, Genre, SetlistRequest, SourceTrackResult, Track, TrackSourceProviderId } from "../src/types";
import { parseCamelot } from "../src/lib/camelot";
import { clamp, seededNoise } from "../src/lib/math";
import { searchSourceProviders } from "./sourceProviders";

const SOURCE_PROVIDERS: TrackSourceProviderId[] = ["audius", "ccmixter", "jamendo"];
const FALLBACK_KEYS: CamelotKey[] = ["5A", "6A", "7A", "8A", "9A", "10A", "11A", "12A", "1A", "2A", "3A", "4A"];

function genreFamily(genre: Genre): "rap" | "dance" {
  return ["rap", "hip hop", "trap", "drill", "r&b"].includes(genre) ? "rap" : "dance";
}

export function requestNeedsSourceCatalog(request: SetlistRequest): boolean {
  return request.genres.some((genre) => genreFamily(genre) === "rap");
}

function normalizeSourceGenre(result: SourceTrackResult, request: SetlistRequest): Genre {
  const haystack = `${result.genre ?? ""} ${result.title} ${result.tags.join(" ")}`.toLowerCase();
  if (/\bdrill\b/.test(haystack)) return "drill";
  if (/\btrap\b/.test(haystack)) return "trap";
  if (/\b(r&b|rnb)\b/.test(haystack)) return "r&b";
  if (/\b(hip[-\s]?hop|hiphop)\b/.test(haystack)) return "hip hop";
  if (/\brap\b/.test(haystack)) return "rap";
  return request.genres[0] ?? "hip hop";
}

function defaultBpm(result: SourceTrackResult, genre: Genre): number {
  const raw = result.bpm;
  if (raw && raw >= 65 && raw <= 155) return raw;
  const seed = seededNoise(`${result.provider}-${result.id}`, 7);
  if (genre === "trap" || genre === "drill") return 138 + Math.round(seed * 8);
  if (genre === "r&b") return 86 + Math.round(seed * 12);
  return 88 + Math.round(seed * 18);
}

function popularity(result: SourceTrackResult): number {
  const seed = seededNoise(`${result.provider}-${result.id}`, 12);
  if (result.provider === "audius") return clamp(0.55 + seed * 0.32);
  if (result.downloadAllowed) return clamp(0.46 + seed * 0.28);
  return clamp(0.38 + seed * 0.24);
}

function waveform(id: string, energy: number): number[] {
  return Array.from({ length: 32 }, (_, index) => {
    const phase = index / 31;
    const intro = clamp(phase / 0.18);
    const outro = clamp((1 - phase) / 0.18);
    const hook = 0.16 * Math.exp(-Math.pow((phase - 0.44) / 0.16, 2));
    const bounce = Math.sin(phase * Math.PI * 6) * 0.04;
    const noise = (seededNoise(id, index) - 0.5) * 0.1;
    return clamp(energy * 0.62 + intro * 0.16 + outro * 0.08 + hook + bounce + noise);
  });
}

function resultToTrack(result: SourceTrackResult, request: SetlistRequest, index: number): Track {
  const genre = normalizeSourceGenre(result, request);
  const id = `source-${result.provider}-${result.id || index}`.replace(/[^a-z0-9-]+/gi, "-").toLowerCase();
  const bpm = defaultBpm(result, genre);
  const energySeed = seededNoise(id, 4);
  const vocal =
    genre === "r&b" ? 0.74 : result.tags.some((tag) => /instrumental|beat/i.test(tag)) ? 0.26 : 0.58 + energySeed * 0.24;
  const energy =
    genre === "trap" || genre === "drill"
      ? 0.68 + energySeed * 0.2
      : genre === "r&b"
        ? 0.48 + energySeed * 0.18
        : 0.56 + energySeed * 0.22;
  const durationSec = result.durationSec && result.durationSec > 80 ? Math.min(result.durationSec, 480) : 210 + index * 7;

  return {
    id,
    title: result.title,
    artist: result.artist,
    genre,
    bpm: Math.round(bpm),
    camelot: parseCamelot(result.key ?? "") ?? FALLBACK_KEYS[index % FALLBACK_KEYS.length],
    durationSec,
    energy: clamp(energy),
    danceability: clamp(0.72 + seededNoise(id, 9) * 0.2),
    popularity: popularity(result),
    groove: clamp(0.7 + seededNoise(id, 10) * 0.22),
    vocal: clamp(vocal),
    bassWeight: clamp(0.62 + seededNoise(id, 11) * 0.24),
    percussion: clamp(0.56 + seededNoise(id, 13) * 0.28),
    brightness: clamp(0.36 + seededNoise(id, 14) * 0.34),
    density: clamp(0.48 + seededNoise(id, 15) * 0.32),
    introBars: result.downloadAllowed ? 16 : 8,
    outroBars: result.downloadAllowed ? 16 : 8,
    breakBars: result.tags.some((tag) => /instrumental|beat/i.test(tag)) ? 8 : 16,
    dropCount: genre === "trap" || genre === "drill" ? 2 : 1,
    tags: Array.from(new Set([genre, result.providerName.toLowerCase(), ...result.tags])).slice(0, 10),
    waveform: waveform(id, clamp(energy)),
    sourceProvider: result.provider,
    sourceUrl: result.sourceUrl,
    downloadUrl: result.downloadUrl,
    license: result.license,
    licenseUrl: result.licenseUrl,
    catalogSource: "source"
  };
}

function uniqueResults(results: SourceTrackResult[]): SourceTrackResult[] {
  const seen = new Set<string>();
  return results.filter((result) => {
    const key = `${result.provider}:${result.id || result.sourceUrl}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

export async function buildSourceCatalog(request: SetlistRequest): Promise<Track[]> {
  const queries = Array.from(
    new Set([
      request.genres.join(" "),
      ...request.genres,
      request.prompt.replace(/\b(i want|create|setlist|playlist|set)\b/gi, "").trim()
    ].filter(Boolean))
  ).slice(0, 4);

  const searches = await Promise.all(queries.map((query) => searchSourceProviders(query, SOURCE_PROVIDERS, 20)));
  const results = uniqueResults(searches.flatMap((search) => search.results))
    .filter((result) => result.title && result.artist)
    .slice(0, 42);

  return results.map((result, index) => resultToTrack(result, request, index));
}
