import type { Router } from "express";
import express from "express";
import type {
  SourceSearchResponse,
  SourceTrackResult,
  TrackSourceProviderId,
  TrackSourceProviderStatus
} from "../src/types";

interface Provider {
  status(): TrackSourceProviderStatus;
  search(query: string, limit: number): Promise<SourceTrackResult[]>;
}

const AUDIUS_DEFAULT_HOST = "https://discoveryprovider.audius.co";

function text(value: unknown, fallback = ""): string {
  if (typeof value === "string" && value.trim()) return value.trim();
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return fallback;
}

function numberValue(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const parsed = Number.parseFloat(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function splitTags(value: unknown): string[] {
  if (Array.isArray(value)) return value.map((entry) => text(entry)).filter(Boolean).slice(0, 8);
  if (typeof value !== "string") return [];
  return value
    .split(/[,#]/)
    .map((entry) => entry.trim())
    .filter(Boolean)
    .slice(0, 8);
}

function compactNotes(notes: Array<string | false | undefined>): string[] {
  return notes.filter((note): note is string => Boolean(note));
}

function clampLimit(limit: number): number {
  return Math.min(25, Math.max(1, Number.isFinite(limit) ? limit : 8));
}

async function fetchJson(url: URL): Promise<unknown> {
  const response = await fetch(url, {
    headers: {
      Accept: "application/json",
      "User-Agent": "DJ Setlist Studio/0.1 (+https://github.com/1alexcis/dj-setlist-studio)"
    }
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body.slice(0, 180)}`);
  }
  return response.json();
}

const audiusProvider: Provider = {
  status() {
    return {
      id: "audius",
      name: "Audius",
      category: "open-catalog",
      configured: true,
      searchable: true,
      requiresCredentials: false,
      notes: "Public open music catalog with streamable metadata; verify each track license/version before gig use."
    };
  },
  async search(query, limit) {
    const host = process.env.AUDIUS_API_HOST ?? AUDIUS_DEFAULT_HOST;
    const appName = process.env.AUDIUS_APP_NAME ?? "dj-setlist-studio";
    const url = new URL("/v1/tracks/search", host);
    url.searchParams.set("query", query);
    url.searchParams.set("app_name", appName);

    const data = (await fetchJson(url)) as { data?: Array<Record<string, unknown>> };
    return (data.data ?? []).slice(0, limit).map((track) => {
      const user = (track.user ?? {}) as Record<string, unknown>;
      const handle = text(user.handle);
      const slug = text(track.slug);
      const audiusId = text(track.id, text(track.track_id));
      const sourceUrl =
        handle && slug ? `https://audius.co/${handle}/${slug}` : `https://audius.co/search/tracks/${encodeURIComponent(query)}`;
      return {
        provider: "audius",
        providerName: "Audius",
        id: audiusId,
        title: text(track.title, "Untitled Audius track"),
        artist: text(user.name, text(user.handle, "Audius artist")),
        genre: text(track.genre) || undefined,
        durationSec: numberValue(track.duration),
        bpm: numberValue(track.bpm),
        key: text(track.musical_key) || undefined,
        license: text(track.license) || undefined,
        sourceUrl,
        streamUrl: audiusId ? `${host}/v1/tracks/${audiusId}/stream?app_name=${encodeURIComponent(appName)}` : undefined,
        downloadAllowed: track.is_downloadable === true || track.is_original_available === true,
        tags: splitTags(track.tags),
        confidenceNotes: compactNotes([
          "Public API result",
          track.is_downloadable === true ? "downloadable on Audius" : "stream/reference only",
          text(track.license) && `license: ${text(track.license)}`
        ])
      };
    });
  }
};

const jamendoProvider: Provider = {
  status() {
    const configured = Boolean(process.env.JAMENDO_CLIENT_ID);
    return {
      id: "jamendo",
      name: "Jamendo",
      category: "open-catalog",
      configured,
      searchable: configured,
      requiresCredentials: true,
      credentialHint: "Set JAMENDO_CLIENT_ID in .env",
      notes: "Creative Commons/Jamendo catalog with explicit download-allowed metadata."
    };
  },
  async search(query, limit) {
    const clientId = process.env.JAMENDO_CLIENT_ID;
    if (!clientId) return [];

    const url = new URL("https://api.jamendo.com/v3.0/tracks/");
    url.searchParams.set("client_id", clientId);
    url.searchParams.set("format", "json");
    url.searchParams.set("limit", String(limit));
    url.searchParams.set("search", query);
    url.searchParams.set("order", "relevance");
    url.searchParams.set("include", "musicinfo licenses");
    url.searchParams.set("audioformat", "mp31");
    url.searchParams.set("type", "single albumtrack");

    const data = (await fetchJson(url)) as { results?: Array<Record<string, unknown>> };
    return (data.results ?? []).map((track) => {
      const licenses = Array.isArray(track.licenses) ? (track.licenses as Array<Record<string, unknown>>) : [];
      const license = licenses[0];
      const musicInfo = (track.musicinfo ?? {}) as Record<string, unknown>;
      const tags = (musicInfo.tags ?? {}) as Record<string, unknown>;
      const genres = Array.isArray(tags.genres) ? tags.genres : [];
      const instruments = Array.isArray(tags.instruments) ? tags.instruments : [];
      const moods = Array.isArray(tags.vartags) ? tags.vartags : [];
      const downloadAllowed = track.audiodownload_allowed === true || track.audiodownload_allowed === "true";

      return {
        provider: "jamendo",
        providerName: "Jamendo",
        id: text(track.id),
        title: text(track.name, "Untitled Jamendo track"),
        artist: text(track.artist_name, "Jamendo artist"),
        genre: text(genres[0]) || undefined,
        durationSec: numberValue(track.duration),
        license: text(license?.name) || undefined,
        licenseUrl: text(license?.url) || undefined,
        sourceUrl: text(track.shareurl, "https://www.jamendo.com"),
        streamUrl: text(track.audio) || undefined,
        downloadUrl: downloadAllowed ? text(track.audiodownload) || undefined : undefined,
        downloadAllowed,
        tags: [...splitTags(genres), ...splitTags(instruments), ...splitTags(moods)].slice(0, 8),
        confidenceNotes: compactNotes([
          "Licensed catalog result",
          downloadAllowed ? "artist allows in-app download link" : "download not allowed by artist",
          text(license?.name) && `license: ${text(license?.name)}`
        ])
      };
    });
  }
};

const internetArchiveProvider: Provider = {
  status() {
    return {
      id: "internet-archive",
      name: "Internet Archive",
      category: "open-catalog",
      configured: true,
      searchable: true,
      requiresCredentials: false,
      notes: "Public audio archive search scoped to netlabels/open audio; license metadata still needs review per item."
    };
  },
  async search(query, limit) {
    const url = new URL("https://archive.org/advancedsearch.php");
    url.searchParams.set("q", `mediatype:audio AND (collection:netlabels OR collection:opensource_audio) AND (${query})`);
    ["identifier", "title", "creator", "licenseurl", "downloads", "date"].forEach((field) =>
      url.searchParams.append("fl[]", field)
    );
    url.searchParams.set("rows", String(limit));
    url.searchParams.set("page", "1");
    url.searchParams.set("output", "json");
    url.searchParams.set("sort[]", "downloads desc");

    const data = (await fetchJson(url)) as { response?: { docs?: Array<Record<string, unknown>> } };
    return (data.response?.docs ?? []).map((item) => {
      const identifier = text(item.identifier);
      const licenseUrl = text(item.licenseurl);
      return {
        provider: "internet-archive",
        providerName: "Internet Archive",
        id: identifier,
        title: text(item.title, identifier || "Archive audio item"),
        artist: text(item.creator, "Archive contributor"),
        license: licenseUrl.includes("creativecommons.org") ? "Creative Commons" : undefined,
        licenseUrl: licenseUrl || undefined,
        sourceUrl: identifier ? `https://archive.org/details/${identifier}` : "https://archive.org/details/audio",
        downloadAllowed: Boolean(licenseUrl),
        tags: ["archive", "netlabel"],
        confidenceNotes: compactNotes([
          "Archive item, not a normalized track",
          licenseUrl ? "license URL present" : "license needs manual review",
          numberValue(item.downloads) !== undefined && `${numberValue(item.downloads)} archive downloads`
        ])
      };
    });
  }
};

const ccMixterProvider: Provider = {
  status() {
    return {
      id: "ccmixter",
      name: "ccMixter",
      category: "open-catalog",
      configured: true,
      searchable: true,
      requiresCredentials: false,
      notes: "Creative Commons remix community; many works require attribution and may be non-commercial."
    };
  },
  async search(query, limit) {
    const url = new URL("https://ccmixter.org/api/query");
    url.searchParams.set("f", "json");
    url.searchParams.set("limit", String(limit));
    url.searchParams.set("search", query);

    const data = (await fetchJson(url)) as Array<Record<string, unknown>>;
    return data.map((upload) => {
      const extra = (upload.upload_extra ?? {}) as Record<string, unknown>;
      const files = Array.isArray(upload.files) ? (upload.files as Array<Record<string, unknown>>) : [];
      const file = files.find((entry) => text(entry.download_url)) ?? files[0];
      const fileInfo = (file?.file_format_info ?? {}) as Record<string, unknown>;
      return {
        provider: "ccmixter",
        providerName: "ccMixter",
        id: text(upload.upload_id),
        title: text(upload.upload_name, "ccMixter upload"),
        artist: text(upload.user_real_name, text(upload.user_name, "ccMixter artist")),
        durationSec: parseDuration(text(fileInfo.ps)),
        bpm: numberValue(extra.bpm),
        license: text(upload.license_name) || undefined,
        licenseUrl: text(upload.license_url) || undefined,
        sourceUrl: text(upload.file_page_url, "https://ccmixter.org"),
        downloadUrl: text(file?.download_url) || undefined,
        downloadAllowed: Boolean(file?.download_url),
        tags: splitTags(upload.upload_tags || extra.usertags),
        confidenceNotes: compactNotes([
          "Creative Commons remix/upload",
          text(upload.license_name) && `license: ${text(upload.license_name)}`,
          numberValue(extra.bpm) !== undefined && `${numberValue(extra.bpm)} BPM from ccMixter`
        ])
      };
    });
  }
};

function parseDuration(value: string): number | undefined {
  const parts = value.split(":").map((part) => Number.parseInt(part, 10));
  if (parts.length === 2 && parts.every(Number.isFinite)) return parts[0] * 60 + parts[1];
  if (parts.length === 3 && parts.every(Number.isFinite)) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return undefined;
}

const providers: Record<TrackSourceProviderId, Provider | undefined> = {
  local: undefined,
  soundcloud: undefined,
  audius: audiusProvider,
  jamendo: jamendoProvider,
  "internet-archive": internetArchiveProvider,
  ccmixter: ccMixterProvider
};

export function sourceProviderStatuses(): TrackSourceProviderStatus[] {
  const localStatus: TrackSourceProviderStatus = {
    id: "local",
    name: "Local Library",
    category: "local",
    configured: true,
    searchable: false,
    requiresCredentials: false,
    notes: "Best production source: import files, crates, M3U, or CSV metadata that the user controls."
  };
  return [
    localStatus,
    audiusProvider.status(),
    jamendoProvider.status(),
    internetArchiveProvider.status(),
    ccMixterProvider.status()
  ];
}

export async function searchSourceProviders(
  query: string,
  requestedProviders: TrackSourceProviderId[],
  limit: number
): Promise<Pick<SourceSearchResponse, "results" | "errors">> {
  const settled = await Promise.all(
    requestedProviders.map(async (providerId) => {
      try {
        const provider = providers[providerId];
        if (!provider) return { providerId, results: [], error: undefined };
        const status = provider.status();
        if (!status.searchable) return { providerId, results: [], error: undefined };
        return { providerId, results: await provider.search(query, clampLimit(limit)), error: undefined };
      } catch (caught) {
        return {
          providerId,
          results: [],
          error: caught instanceof Error ? caught.message : "Source search failed"
        };
      }
    })
  );

  return settled.reduce<Pick<SourceSearchResponse, "results" | "errors">>(
    (response, result) => {
      response.results.push(...result.results);
      if (result.error) {
        response.errors.push({
          provider: result.providerId,
          message: result.error
        });
      }
      return response;
    },
    { results: [], errors: [] }
  );
}

export function sourceProvidersRouter(): Router {
  const router = express.Router();

  router.get("/", (_req, res) => {
    res.json({ providers: sourceProviderStatuses() });
  });

  router.get("/search", async (req, res) => {
    const query = typeof req.query.q === "string" ? req.query.q.trim() : "";
    const requestedProviders =
      typeof req.query.providers === "string"
        ? req.query.providers
            .split(",")
            .map((provider) => provider.trim() as TrackSourceProviderId)
            .filter((provider) => providers[provider])
        : (["audius", "internet-archive", "ccmixter", "jamendo"] as TrackSourceProviderId[]);
    const limit = clampLimit(typeof req.query.limit === "string" ? Number.parseInt(req.query.limit, 10) : 6);

    if (!query) {
      res.status(400).json({ error: "q is required" });
      return;
    }

    const search = await searchSourceProviders(query, requestedProviders, limit);

    const response: SourceSearchResponse = {
      query,
      providers: sourceProviderStatuses(),
      results: search.results,
      errors: search.errors
    };

    res.json(response);
  });

  return router;
}
