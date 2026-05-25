import { useEffect, useState, useRef } from "react";

export function useSSEStream(
  url: string,
  params: Record<string, string | undefined> | null
) {
  const [data, setData] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);
  // track which "session" of streaming we're in
  const streamKeyRef = useRef<number>(0);

  useEffect(() => {
    if (!params) return;

    // Bump the key so any in-flight async callbacks from the OLD stream
    // can detect they are stale and bail out before touching state
    const currentKey = ++streamKeyRef.current;

    // Reset state synchronously BEFORE the async fetch starts
    setData("");
    setDone(false);
    setError(null);

    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    // We no longer use URL query strings because they cause HTTP 431 errors when history is long.
    const fullUrl = url;

    async function fetchStream() {
      try {
        const response = await fetch(fullUrl, {
          method: "POST",
          signal: controller.signal,
          headers: { 
            "Accept": "text/event-stream",
            "Content-Type": "application/json"
          },
          body: JSON.stringify(params),
        });

        if (!response.ok) {
          if (currentKey !== streamKeyRef.current) return; // stale
          setError(`HTTP error: ${response.status}`);
          return;
        }

        const reader = response.body?.getReader();
        if (!reader) { setError("No response body"); return; }

        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done: streamDone } = await reader.read();
          if (streamDone) break;

          // GUARD: if a new stream started, stop processing old one
          if (currentKey !== streamKeyRef.current) {
            reader.cancel();
            return;
          }

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed || !trimmed.startsWith("data:")) continue;
            const raw = trimmed.slice(5).trim();
            if (raw === "[DONE]") { setDone(true); reader.cancel(); return; }
            try {
              const payload = JSON.parse(raw);
              if (payload.token !== undefined && payload.token !== null) {
                // Only append if still the current stream
                if (currentKey === streamKeyRef.current) {
                  setData((prev) => prev + payload.token);
                }
              }
              if (payload.done === true) {
                if (currentKey === streamKeyRef.current) setDone(true);
                reader.cancel();
                return;
              }
            } catch { /* ignore non-JSON */ }
          }
        }
        if (currentKey === streamKeyRef.current) setDone(true);
      } catch (err: any) {
        if (err.name !== "AbortError" && currentKey === streamKeyRef.current) {
          setError(`Stream error: ${err.message}`);
        }
      }
    }

    fetchStream();
    return () => { controller.abort(); };
  }, [url, JSON.stringify(params)]);

  return { data, error, done };
}