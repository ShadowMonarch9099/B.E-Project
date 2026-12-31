"use client";

import { createContext, useContext, useEffect, useState } from "react";

// The research view: file analysis, OCR figures, the router's reasoning, removed sentences, model
// names. Everyday users never see it. Open the app with ?details=on (or off); the browser remembers.
const KEY = "sakshya.details";

const DetailsContext = createContext<{ on: boolean }>({ on: false });

export function DetailsProvider({ children }: { children: React.ReactNode }) {
  const [on, setOn] = useState(false);
  useEffect(() => {
    try {
      const wanted = new URLSearchParams(window.location.search).get("details");
      if (wanted === "on" || wanted === "off") window.localStorage.setItem(KEY, wanted === "on" ? "1" : "0");
      setOn(window.localStorage.getItem(KEY) === "1");
    } catch {
      /* storage blocked: stay off */
    }
  }, []);
  return <DetailsContext.Provider value={{ on }}>{children}</DetailsContext.Provider>;
}

export function useDetails() {
  return useContext(DetailsContext);
}

/** Matches a CSS media query; false during server rendering. */
export function useMedia(query: string): boolean {
  const [match, setMatch] = useState(false);
  useEffect(() => {
    const m = window.matchMedia(query);
    const update = () => setMatch(m.matches);
    update();
    m.addEventListener("change", update);
    return () => m.removeEventListener("change", update);
  }, [query]);
  return match;
}
