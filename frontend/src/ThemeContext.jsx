import { createContext, useContext, useEffect } from "react";

// ---------------------------------------------------------------------------
// ThemeContext — FireSight AI uses light theme only.
// Dark theme has been removed per production requirements.
// This context exists to satisfy component imports that call useTheme();
// it always returns { theme: "light" }.
// ---------------------------------------------------------------------------

const ThemeCtx = createContext({ theme: "light", setTheme: () => {} });

export function ThemeProvider({ children }) {
  useEffect(() => {
    // Always enforce light theme — remove any dark attribute that may have
    // been saved in localStorage from a previous version
    document.documentElement.removeAttribute("data-theme");
    try { localStorage.removeItem("fs_theme"); } catch {}
  }, []);

  return (
    <ThemeCtx.Provider value={{ theme: "light", setTheme: () => {} }}>
      {children}
    </ThemeCtx.Provider>
  );
}

export const useTheme = () => useContext(ThemeCtx);
